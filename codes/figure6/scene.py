"""blender -b -t 6 --factory-startup --python-exit-code 1 -P scene.py -- 2200
One orthographic view of 4520 stepped lower margins, no height interpolation.
The embedded material colours encode both endpoints of each interval.
"""
import bpy, csv, math, sys
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'margins.csv').open()))
assert len(rows)==4520
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.render.engine='CYCLES'
sc.cycles.samples=16
sc.cycles.use_denoising=False
sc.cycles.max_bounces=2
sc.render.film_transparent=True
sc.view_settings.view_transform='Standard'
sc.render.image_settings.file_format='PNG'
sc.render.image_settings.color_mode='RGBA'
sc.render.image_settings.color_depth='8'
sc.render.resolution_percentage=100
width=int(sys.argv[sys.argv.index('--')+1]) if '--' in sys.argv else 2200
sc.render.resolution_x=width; sc.render.resolution_y=int(.8*width)
sc.render.filepath='//surface.png'
world=bpy.data.worlds.new('Diffuse sky')
world.use_nodes=True
world.node_tree.nodes.get('Background').inputs[0].default_value=(.66,.72,.79,1)
world.node_tree.nodes.get('Background').inputs[1].default_value=.84
sc.world=world
def material(name,c):
    m=bpy.data.materials.new(name); m.use_nodes=True
    m.diffuse_color=(*c,1)
    node=m.node_tree.nodes.get('Principled BSDF')
    node.inputs[0].default_value=m.diffuse_color
    node.inputs['Roughness'].default_value=.84
    node.inputs['Specular'].default_value=.16
    return m
palette={k:material(k,c) for k,c in {'pass':(.002,.188,.179),'open':(.39,.477,.555),'fail':(.61,.115,.018)}.items()}
side={k:material(k+' / risers',tuple(.77*c for c in v.diffuse_color[:3])) for k,v in palette.items()}
# Group cells by strip. Heights are rigorous lower margins, not point predictions.
X,Y,Z=8.,5.6,.49
def point(j,q,m):return Vector(((j-.15)*32,(q-50)*.224,(m+4.5)*Z))
states=['fail','open','pass']
def strip(k):
    verts=[]; faces=[]; colors=[]
    cells=[r for r in rows if round(float(r['j0'])*160)==k]
    assert cells[0]['q0']=='50.0' and cells[-1]['q1']=='75.0'
    for r in cells:
        a,b,q0,q1=[float(r[name]) for name in ['j0','j1','q0','q1']]
        low=int(r['lower_100nV'])/1.e8
        shade=states.index(r['status'])
        v=len(verts)
        assert -4.5<low<4
        verts.extend(point(j,q,z) for z in (-4.5,low) for j,q in [(a,q0),(b,q0),(b,q1),(a,q1)])
        faces.extend([(v+3,v+2,v+1,v),(v+4,v+5,v+6,v+7)]+[(v+i,v+(i+1)%4,v+(i+1)%4+4,v+i+4) for i in range(4)])
        colors.extend([shade+3,shade]+[shade+3]*4)
    me=bpy.data.meshes.new('Feed cells');me.from_pydata(verts,[],faces);me.update()
    obj=bpy.data.objects.new(f'Current strip {k:02d}',me)
    sc.collection.objects.link(obj)
    obj['strip']=k
    for group in [palette,side]:
        for state in states:me.materials.append(group[state])
    for poly,ix in zip(me.polygons,colors):poly.material_index=ix
    be=obj.modifiers.new('Edge highlight','BEVEL');be.width=.002;be.segments=1
for k in range(24,64):strip(k)
def orient(o,d): o.rotation_euler=d.to_track_quat('-Z','Y').to_euler()
cam=bpy.data.cameras.new('Orthographic data camera')
cam.type='ORTHO';cam.ortho_scale=10.25
c=bpy.data.objects.new('Data camera',cam);sc.collection.objects.link(c); sc.camera=c
theta=math.radians(21); phi=math.radians(25)
eye=Vector((math.sin(theta)*math.cos(phi),-math.cos(theta)*math.cos(phi),math.sin(phi)))
target=Vector((X/2,Y/2,4.2*Z))
c.location=target+eye*26
orient(c,-eye)
for name,loc,energy,size in [('Key',(-1,-3,12),1400,7),('Fill',(11,3,9),800,6)]:
    light=bpy.data.lights.new(name,'AREA');light.energy=energy;light.size=size
    o=bpy.data.objects.new(name,light);sc.collection.objects.link(o);o.location=loc;orient(o,target-o.location)
bpy.context.view_layer.update()
with (root/'projection.tex').open('w') as f:
    def project(label,j,q,m):
        uv=world_to_camera_view(sc,c,point(j,q,m))
        assert 0<uv.x<1 and 0<uv.y<1
        f.write('\\coordinate ('+label+') at (%.5f,%.5f);\n'%(uv.x*200,uv.y*160))
    for j in (15,20,25,30,35,40):project('x'+str(j),j/100,50,-4.5)
    for q in (50,60,70,75):project('y'+str(q),.40,q,-4.5)
    for k,m in enumerate([-4.5,-4,-2,0,2,4]):
        for label,j,q in [('z',.15,50),('b',.15,75),('e',.4,75)]:project(label+str(k),j,q,m)
    for q in (60,70):
        edges=[]
        for k in range(24,64):
            row,=[r for r in rows if float(r['q0'])<=q<float(r['q1']) and int(float(r['j0'])*160)==k]
            for i in [k,k+1]:
                label=f'path{q}n{len(edges)}'
                project(label,i/160,q,int(row['lower_100nV'])/1e8)
                edges.append('('+label+')')
        f.write('\\def\\'+('sixty' if q==60 else 'seventy')+'{'+'--'.join(edges)+'}\n')
bpy.data.texts.new('margins.csv').write((root/'margins.csv').read_text())
bpy.context.preferences.filepaths.save_version=0
for area in bpy.context.screen.areas:
    if area.type=='VIEW_3D':
        area.spaces.active.region_3d.view_perspective='CAMERA'
        area.spaces.active.shading.color_type='MATERIAL'
bpy.ops.wm.save_as_mainfile(filepath=str(root/'Operating_margin.blend'))
bpy.ops.render.render(write_still=True)
