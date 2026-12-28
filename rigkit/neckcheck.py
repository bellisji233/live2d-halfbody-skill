"""Inspect the ear-to-collar seam without relying on hair to cover the cut.
python -m rigkit.neckcheck path/to/Model.model3.json --out work/neck
Requires a standard rigkit neck and face with an unrotated, unwarped rest atlas.
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .core import Model
from .render import _raster


def crop_texture(tex, uv):
    scale = np.array(tex.size)
    xy = uv * scale
    xy[:, 1] = scale[1] - xy[:, 1]
    lo = np.maximum(0, np.floor(xy.min(0)).astype(int) - 2)
    hi = np.minimum(scale, np.ceil(xy.max(0)).astype(int) + 2)
    crop = np.asarray(tex.crop((*lo, *hi)).convert('RGBA'), np.float32) / 255
    coords = (xy - lo) / (hi - lo)
    coords[:, 1] = 1 - coords[:, 1]
    return crop, coords, xy - lo


def draw(g, i, positions, image, origin, shape):
    tex, uv = image
    target = np.zeros((*shape, 4), np.float32)
    _raster(target, positions[i] - origin, uv, g['triangles'][i], tex, g['opacities'][i])
    return target


def contour(alpha, origin_y, band):
    """Subpixel silhouette displacement from a 12 px chord, inside the chosen band."""
    start, end = band
    lo, hi = start - origin_y, end - origin_y
    if lo < 0 or hi > len(alpha) or hi - lo < 13:
        raise ValueError('Choose at least 13 rows inside the neck in every pose')
    a = alpha[lo:hi]
    inside = a >= .5
    if not np.all(inside.any(axis=1)) or np.any(np.diff(inside.astype(int), axis=1).clip(0).sum(axis=1) != 1):
        raise ValueError('Expected a single continuous neck in every contour row')
    peaks = []
    for channel in (a, a[:, ::-1]):
        rows = np.arange(len(a))
        idx = (channel >= .5).argmax(axis=1)
        if idx.min() < 1:
            raise ValueError('Contour clipped')
        low = channel[rows, idx-1]
        edge = idx - 1 + (.5-low)/(channel[rows, idx]-low)
        peaks.append(round(float(np.abs(edge[6:-6] - .5*(edge[:-12]+edge[12:])).max()), 3))
    return peaks


def inspect(manifest, out, fraction=.10, steps=3, contour_y=None):
    if not 0 < fraction < .5 or steps < 3 or steps % 2 == 0:
        raise ValueError('Use a fraction in (0, 0.5) and an odd step count >= 3')
    manifest, out = Path(manifest), Path(out)
    refs = json.loads(manifest.read_text(encoding='utf-8'))['FileReferences']
    model = Model(str(manifest.parent / refs['Moc']))
    names = model.drawable_ids
    if not {'Neck', 'Face_Skin'}.issubset(names):
        raise ValueError('Requires separate Neck and Face_Skin. Inspect this split manually.')
    if not {'ParamAngleX','ParamAngleY','ParamAngleZ'}.issubset(model.param_ids):
        raise ValueError('Expected rigkit XYZ head parameters')
    for name in ('ParamAngleX', 'ParamAngleY', 'ParamAngleZ'):
        index = model.param_ids.index(name)
        if model.param_min[index] > -30 or model.param_max[index] < 30:
            raise ValueError('Requires XYZ parameter ranges covering [-30, 30]')
    neck = names.index('Neck')
    others = [names.index(n) for n in ('Body','Ear_L','Ear_R','Face_Skin') if n in names]
    model.reset_params()
    model.update()
    g = model.geometry()
    if any(g['masks'][i] for i in [neck] + others):
        raise ValueError('Clipped neck, body or head. Inspect the actual masked render instead.')
    texs = [Image.open(manifest.parent / path) for path in refs['Textures']]
    images = {}
    for i in [neck] + others:
        crop, uv, xy = crop_texture(texs[g['texture_indices'][i]], g['uvs'][i])
        images[i] = crop, uv
        if i == neck:
            rest = model.to_pixels(g['positions'][i])
            # Tag the cap using the *source* row, never the animated height.
            scale = np.ptp(xy, axis=0) / np.maximum(np.ptp(rest, axis=0), 1.e-5)
            shift = xy - rest * scale
            if np.max(np.ptp(shift, axis=0)) > 1:
                raise ValueError('Non-affine neck UVs. Mark the cap by hand on this atlas.')
            cut = xy[:, 1].min() + fraction * np.ptp(xy[:, 1])
            mask = crop.copy()
            mask[round(cut):, :, 3] = 0
            if mask[:, :, 3].max() <= 12/255:
                raise ValueError('Empty neck cap. Check the atlas and increase --cap-fraction.')
            cap = mask, uv
    for tex in texs:
        tex.close()
    out.mkdir(parents=True, exist_ok=True)
    rows, pictures = [], []
    values = np.linspace(-30,30,steps)
    for x,y,z in itertools.product(values, repeat=3):
        model.reset_params()
        model.set_params(dict(ParamAngleX=float(x),ParamAngleY=float(y),ParamAngleZ=float(z)))
        model.update()
        g = model.geometry()
        if g['opacities'][neck] < .5 or g['opacities'][names.index('Face_Skin')] < .5:
            raise ValueError('Neck or face hidden. Check the active pose and expressions.')
        pos = {i:model.to_pixels(g['positions'][i]) for i in images}
        bounds = pos[neck]
        origin = np.floor(bounds.min(0)).astype(int) - 12
        shape = tuple((np.ceil(bounds.max(0)).astype(int) + 12 - origin)[::-1])
        screen = draw(g,neck,pos,images[neck],origin,shape)
        band = draw(g,neck,pos,cap,origin,shape)[:,:,3]
        row = dict(x=float(x), y=float(y), z=float(z))
        if contour_y:
            row['bend_left_right'] = contour(screen[:, :, 3], origin[1], contour_y)
        for i in sorted(others,key=lambda k:g['render_orders'][k]):
            if g['render_orders'][i] <= g['render_orders'][neck]:
                continue
            layer = draw(g,i,pos,images[i],origin,shape)
            band *= 1 - layer[:,:,3]
            screen = layer + screen * (1 - layer[:,:,3,None])
        exposed = band > 12/255
        rows.append(dict(row, pixels=int(exposed.sum())))
        if x in (-30,0,30) and y in (-30,0,30) and z in (-30,0,30):
            rgb = screen[:,:,:3] + (1-screen[:,:,3,None])*[.12,.18,.26]
            rgb[exposed] = [1,.08,.43]
            image = Image.fromarray((rgb.clip(0,1)*255).astype('uint8'))
            pictures.append((image, f'X{x:+.0f}  Y{y:+.0f}  Z{z:+.0f}   {int(exposed.sum())} px'))
    side = max([192]+[max(im.size) for im,_ in pictures])
    sheet = Image.new('RGB',(side*3,(side+25)*9),'#f1f5fa')
    pen = ImageDraw.Draw(sheet)
    for j,(im,caption) in enumerate(pictures):
        px,py=(j%3)*side,(j//3)*(side+25)
        pen.text((px+5,py+5),caption,fill='#163155')
        sheet.paste(im,(px+(side-im.width)//2,py+22+(side-im.height)//2))
    sheet.save(out/'neck.png')
    data = dict(cap_fraction=fraction, contour_y=contour_y, poses=len(rows), flagged=sum(r['pixels']>0 for r in rows),
                worst=max(rows,key=lambda r:r['pixels']), samples=rows)
    (out/'neck.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    print(manifest.parent.name, data['flagged'], '/',len(rows),data['worst'],flush=True)
    return data


if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('manifest',type=Path)
    cmd.add_argument('--out',type=Path,required=True)
    cmd.add_argument('--cap-fraction',type=float,default=.10)
    cmd.add_argument('--steps',type=int,default=3)
    cmd.add_argument('--contour-y', type=int, nargs=2, metavar=('TOP', 'BOTTOM'),
                     help='Measure both isolated edges inside these canvas rows [TOP,BOTTOM)')
    args=cmd.parse_args()
    inspect(args.manifest,args.out,args.cap_fraction, args.steps, args.contour_y)
