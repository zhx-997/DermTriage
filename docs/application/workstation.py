import argparse
import math
import sys
from math import cos, pi, radians, sin
from pathlib import Path

import bpy
from mathutils import Vector

# Blender runs this file directly. The caption renderer uses the same timing module.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from workstation_motion import END, FIELD_VIEW, FPS, LIFT_START, PROBE_VIEW, SCREEN_TIMES, TRAVEL_MM, ramp, state_at

MM = 0.001
X, Y = -190, -95
SURFACE = 56


def m(point):
    return Vector(point) * MM


def rgb(value):
    srgb = [int(value[i:i+2], 16)/255 for i in (0, 2, 4)]
    return tuple(c/12.92 if c <= 0.04045 else ((c+.055)/1.055)**2.4 for c in srgb) + (1,)


def finish(name, color, rough=.4, metal=0, coat=.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgb(color)
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = .19
    return mat


def emission(name, color, strength):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    e = nodes.new("ShaderNodeEmission")
    e.name = "Light"
    e.inputs["Color"].default_value = rgb(color)
    e.inputs["Strength"].default_value = strength
    links.new(e.outputs[0], nodes.get("Material Output").inputs["Surface"])
    return mat


def shade_mesh(obj, mat, parent=None, bevel=0):
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    if bevel:
        modifier = obj.modifiers.new("Edge radius","BEVEL")
        modifier.width = MM*bevel
        modifier.segments = 4
        modifier.harden_normals = True
        obj.modifiers.new("Face normals","WEIGHTED_NORMAL")
    return obj


def empty(name, location, parent=None):
    obj = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(obj)
    obj.location = m(location)
    if parent is not None:
        obj.parent=parent
    return obj


def box(name, center, dims, mat, bevel=0, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1,location=m(center))
    obj = bpy.context.object
    obj.name=name
    for p in obj.data.vertices:
        p.co=Vector((p.co.x*dims[0],p.co.y*dims[1],p.co.z*dims[2]))*MM
    return shade_mesh(obj,mat,parent,bevel)


def cylinder(name,center,radius,height,mat,bevel=0,parent=None,segments=96):
    bpy.ops.mesh.primitive_cylinder_add(vertices=segments,radius=radius*MM,depth=height*MM,location=m(center))
    obj=bpy.context.object
    obj.name=name
    for p in obj.data.polygons:
        p.use_smooth=len(p.vertices)==4
    return shade_mesh(obj,mat,parent,bevel)


def turned(name,center,profile,mat,parent=None,segments=128,closed=True):
    # A section is specified in millimetres, ordered from the lower outer lip upward.
    points=[]
    faces=[]
    for r,z in profile:
        points.extend([m((r*cos(2*pi*i/segments),r*sin(2*pi*i/segments),z)) for i in range(segments)])
    for j in range(len(profile) if closed else len(profile)-1):
        k=(j+1)%len(profile)
        for i in range(segments):
            n=(i+1)%segments
            faces.append((j*segments+i,j*segments+n,k*segments+n,k*segments+i))
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(points,[],faces)
    mesh.update()
    for face in mesh.polygons:
        face.use_smooth=True
    obj=bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    obj.location=m(center)
    return shade_mesh(obj,mat,parent)


def annulus(name,center,outer,inner,h,mat,parent=None,edge=.24):
    b=min(edge,h*.3,(outer-inner)*.35)
    d=h/2
    profile=[(outer-b,-d),(outer,-d+b),(outer,d-b),(outer-b,d),
             (inner+b,d),(inner,d-b),(inner,-d+b),(inner+b,-d)]
    return turned(name,center,profile,mat,parent)


def noise(tree,co,scale,detail,roughness):
    node=tree.nodes.new("ShaderNodeTexNoise")
    node.inputs["Scale"].default_value=scale
    node.inputs["Detail"].default_value=detail
    node.inputs["Roughness"].default_value=roughness
    tree.links.new(co,node.inputs["Vector"])
    return node


def vec(tree,mode,a,b):
    v=tree.nodes.new("ShaderNodeVectorMath")
    v.operation=mode
    tree.links.new(a,v.inputs[0])
    if isinstance(b,tuple):
        v.inputs[1].default_value=b
    else:
        tree.links.new(b,v.inputs[1])
    return v.outputs[0]


def palette(tree,amount,stops):
    node=tree.nodes.new("ShaderNodeValToRGB")
    scale=node.color_ramp
    scale.interpolation="EASE"
    scale.elements.remove(scale.elements[1])
    for index,(v,hex_color) in enumerate(stops):
        e=scale.elements[0] if index==0 else scale.elements.new(v)
        e.position=v
        e.color=rgb(hex_color)
    tree.links.new(amount,node.inputs[0])
    return node.outputs[0]


def bump(tree,source,depth,strength):
    b=tree.nodes.new("ShaderNodeBump")
    b.inputs["Distance"].default_value=depth*MM
    b.inputs["Strength"].default_value=strength
    tree.links.new(source,b.inputs["Height"])
    tree.links.new(b.outputs["Normal"],tree.nodes["Principled BSDF"].inputs["Normal"])


def phantom():
    mat=finish("Pigmented silicone","DEAE96",.52,coat=.05)
    tree=mat.node_tree
    bs=tree.nodes["Principled BSDF"]
    bs.inputs["Subsurface Weight"].default_value=.047
    bs.inputs["Subsurface Scale"].default_value=.26*MM
    uv=tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"]
    xy=vec(tree,"SUBTRACT",uv,(.501,.499,1))
    xy=vec(tree,"MULTIPLY",xy,(1.05,1.31,0))
    for size,scale in [(27,.084),(95,.023),(350,.010)]:
        field=noise(tree,uv,size,3,.64)
        centered=vec(tree,"SUBTRACT",field.outputs["Color"],(.5,.5,.5))
        offset=vec(tree,"MULTIPLY",centered,(scale,scale,0))
        xy=vec(tree,"ADD",xy,offset)
    radius=tree.nodes.new("ShaderNodeVectorMath")
    radius.operation="LENGTH"
    tree.links.new(xy,radius.inputs[0])
    base=palette(tree,radius.outputs["Value"],[
        (0,"2C1720"),(.015,"412127"),(.024,"613328"),(.035,"854831"),
        (.043,"985139"),(.050,"B96F53"),(.057,"D79070"),(.071,"E3AC91"),(.12,"E6B69D")])
    tone=noise(tree,uv,93,5,.66)
    mottled=palette(tree,tone.outputs["Fac"],[(.22,"643433"),(.38,"A5604D"),(.51,"ECA573"),
                                                (.62,"FFDFBA"),(.8,"FFD4C9")])
    mixed=tree.nodes.new("ShaderNodeMixRGB")
    mixed.blend_type="MULTIPLY"
    mixed.inputs[0].default_value=.44
    tree.links.new(base,mixed.inputs[1])
    tree.links.new(mottled,mixed.inputs[2])
    stipple=noise(tree,uv,256,2,.55)
    grain=palette(tree,stipple.outputs["Fac"],[(.25,"582D23"),(.34,"BE846D"),
                           (.46,"F3D3C5"),(.58,"FFF9ED"),(.73,"F5CFAD")])
    pattern=tree.nodes.new("ShaderNodeMixRGB")
    pattern.blend_type="MULTIPLY"
    pattern.inputs[0].default_value=.36
    tree.links.new(mixed.outputs[0],pattern.inputs[1])
    tree.links.new(grain,pattern.inputs[2])
    tree.links.new(pattern.outputs[0],bs.inputs["Base Color"])
    pores=noise(tree,uv,370,4,.63)
    bump(tree,pores.outputs["Fac"],.076,.65)
    return cylinder("Silicone imaging phantom",(X,Y,SURFACE-7),56,14,mat,2.35,segments=192)


def point_at(obj,target):
    obj.rotation_euler=(m(target)-obj.location).to_track_quat('-Z','Y').to_euler()


def softbox(name,loc,target,power,width,height,color=(1,1,1)):
    lamp=bpy.data.lights.new(name,"AREA")
    lamp.shape="RECTANGLE"
    lamp.size=width*MM
    lamp.size_y=height*MM
    lamp.energy=power
    lamp.color=color
    obj=bpy.data.objects.new(name,lamp)
    bpy.context.collection.objects.link(obj)
    obj.location=m(loc)
    point_at(obj,target)
    return obj


def camera(scene):
    data=bpy.data.cameras.new("Camera")
    obj=bpy.data.objects.new("Camera",data)
    bpy.context.collection.objects.link(obj)
    data.clip_start=.0005
    data.clip_end=30
    data.sensor_width=36
    scene.camera=obj
    return obj


def setup(device,samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.world=bpy.data.worlds.new("Soft daylight")
    scene.world.use_nodes=True
    bg=scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value=(.68,.79,1,1)
    bg.inputs["Strength"].default_value=.32
    scene.render.engine="CYCLES"
    if device!="CPU":
        prefs=bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type=device
        prefs.refresh_devices()
        devices=[d for d in prefs.devices if d.type == device]
        if not devices:
            raise RuntimeError("No renderer for selected compute device")
        for d in prefs.devices:
            d.use=(d.type == device)
        scene.cycles.device="GPU"
    scene.cycles.samples=samples
    scene.cycles.use_denoising=True
    scene.cycles.use_adaptive_sampling=True
    scene.cycles.adaptive_threshold=.025
    scene.cycles.max_bounces=6
    scene.cycles.diffuse_bounces=3
    scene.cycles.glossy_bounces=4
    scene.cycles.transmission_bounces=5
    scene.cycles.sample_clamp_indirect=5
    scene.cycles.use_animated_seed=False
    scene.render.use_persistent_data=True
    scene.render.fps=FPS
    scene.frame_start=1
    scene.frame_end=END
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format="PNG"
    scene.render.image_settings.color_mode="RGB"
    scene.render.image_settings.compression=20
    scene.render.use_stamp=False
    scene.view_settings.view_transform="AgX"
    scene.view_settings.look="AgX - Medium High Contrast"
    scene.view_settings.exposure=0
    scene.render.use_file_extension=True
    return scene


def render_phantom(scene,output):
    phantom()
    cam=camera(scene)
    cam.data.type="ORTHO"
    cam.location=m((X,Y,SURFACE+76))
    cam.data.ortho_scale=.022
    cam.rotation_euler=(0,0,0)
    for i in range(8):
        a=i*pi/4
        softbox(f"Ring illumination {i}",(X+16*cos(a),Y+16*sin(a),SURFACE+23),
                (X,Y,SURFACE),.00185,6,6,(1,.97,.93))
    scene.render.resolution_x=1024
    scene.render.resolution_y=1024
    scene.render.filepath=str(output/"capture.png")
    bpy.ops.render.render(write_still=True)


def polymers():
    table = {
        "shell": ("F2F7FA", .29, .06, .30), "ice": ("D3E1E9", .29, .32, .08),
        "graphite": ("1D2938", .33, .26, .16), "black": ("0B1019", .25, .14, .28),
        "rubber": ("172332", .58, 0, .02), "navy": ("12345B", .28, .32, .18),
        "blue": ("0365BF", .23, .46, .28), "cyan": ("129CB8", .31, .38, .16),
        "steel": ("CDD7DE", .23, .92, .24), "chrome": ("DBE2EA", .115, .97, .21),
        "alloy": ("B6C6D3", .31, .79, .08), "mark": ("304461", .5, .05, 0),
        "quartz": ("BDC9D1", .34, .04, .11), "cabinet": ("879DB3", .42, .08, .03),
        "wall": ("6F8EA7", .70, 0, 0), "light": ("DFEAF2", .5, .03, 0),
        "key": ("EFF1F4", .41, .05, .08), "foam": ("678999", .65, 0, 0),
        "glass": ("C5F6FF", .08, .02, .06), "lens": ("153764", .063, .57, .55),
        "smoke": ("637987", .19, .33, .22), "paper": ("E7E9E9", .69, .0, 0),
        "leaf": ("336F53", .39, 0, .11), "shoot": ("65986F", .4, 0, .14),
        "ceramic": ("F2F0EA", .24, 0, .31), "soil": ("51453D", .8, 0, 0),
    }
    mats={key:finish(key,*v) for key,v in table.items()}
    for key,distance,strength in [("shell",.009,.24),("alloy",.008,.25),("rubber",.020,.38),
                                  ("quartz",.025,.26),("soil",1.5,.81)]:
        tree=mats[key].node_tree
        co=tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]
        grain=noise(tree,co,5200 if key!="quartz" else 1650,2,.54)
        bump(tree,grain.outputs["Fac"],distance,strength)
    for key,dark,light in [("leaf","104431","4D9661"),("shoot","24563C","80A852")]:
        tree=mats[key].node_tree
        co=tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"]
        grain=noise(tree,co,4.6,4,.6)
        color=palette(tree,grain.outputs["Fac"],[(.24,dark),(.71,light)])
        tree.links.new(color,tree.nodes["Principled BSDF"].inputs["Base Color"])
        bump(tree,grain.outputs["Fac"],.15,.32)
    clear=mats["glass"].node_tree.nodes["Principled BSDF"]
    clear.inputs["Transmission Weight"].default_value=.965
    clear.inputs["IOR"].default_value=1.49
    mats["on"]=emission("Status","75F4FF",3.4)
    mats["led"]=emission("Light guide","048AFF",1.75)
    mats["ring"]=emission("Coaxial LED","D9F5FF",2.8)
    mats["window"]=emission("Daylight","D2E9FF",1.44)
    return mats


def label(body,pos,size,mat,parent=None,angles=(90,0,0),depth=.017):
    data=bpy.data.curves.new("Ink","FONT")
    data.body=body
    data.align_x="CENTER"
    data.align_y="CENTER"
    data.size=size*MM
    data.extrude=depth*MM
    data.resolution_u=8
    obj=bpy.data.objects.new("Label "+body,data)
    bpy.context.collection.objects.link(obj)
    obj.location=m(pos)
    obj.rotation_euler=tuple(radians(a) for a in angles)
    return shade_mesh(obj,mat,parent)


def wire(name,points,radius,mat,parent=None):
    spline=bpy.data.curves.new(name,"CURVE")
    spline.dimensions="3D"
    spline.resolution_u=14
    spline.bevel_depth=radius*MM
    spline.bevel_resolution=4
    spline.use_fill_caps=True
    path=spline.splines.new("BEZIER")
    path.bezier_points.add(len(points)-1)
    for control,position in zip(path.bezier_points,points,strict=True):
        control.co=m(position)
        control.handle_left_type="AUTO"
        control.handle_right_type="AUTO"
    obj=bpy.data.objects.new(name,spline)
    bpy.context.collection.objects.link(obj)
    return shade_mesh(obj,mat,parent)


def radial(name,origin,radius,h,angles,dims,mat,parent=None):
    # Rotate one mesh around a common axis; all tick marks share a single draw object.
    points=[]
    faces=[]
    dx,dy,dz=(v*.5 for v in dims)
    for angle in angles:
        a=radians(angle)
        start=len(points)
        for z in (-dz,dz):
            for x,y in [(-dx,-dy),(dx,-dy),(dx,dy),(-dx,dy)]:
                points.append(m(((x+radius)*cos(a)-y*sin(a),
                                 (x+radius)*sin(a)+y*cos(a),h+z)))
        for face in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
            faces.append(tuple(start+i for i in face))
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(points,[],faces)
    mesh.update()
    obj=bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    obj.location=m(origin)
    return shade_mesh(obj,mat,parent)


def base(mats):
    for dx in (-91,91):
        for dy in (-89,89):
            cylinder("Rubber isolator",(X+dx,-47+dy,3),14,6,mats["rubber"],1)
    box("Base seal",(X,-47,9),(235,253,10),mats["navy"],4.9)
    box("Cast base",(X,-47,17),(240,258,19),mats["shell"],8.8)
    box("Control inset",(X,-176.1,16.4),(75,1.2,11.5),mats["steel"],.54)
    label("D e r m T r i a g e",(X,-176.78,16.4),6.9,mats["navy"])
    for dx in (-85,85):
        cylinder("Centering insert",(X+dx,Y,26.8),4.6,1.2,mats["alloy"],.42)
        cylinder("Centering key",(X+dx,Y,27.41),2.2,.12,mats["mark"],segments=6)
    cylinder("Sample socket",(X,Y,30),80,7.5,mats["alloy"],1.65)
    cylinder("Holder gasket",(X,Y,34.5),77.8,3,mats["navy"],.63)
    cylinder("Sample carrier",(X,Y,38.9),76,6.3,mats["steel"],1.16)
    annulus("Retaining rim",(X,Y,43.7),75.8,57,5.8,mats["alloy"],edge=.84)
    annulus("Insert seat",(X,Y,44.8),57.5,55.95,5.6,mats["graphite"],edge=.3)
    annulus("Scale face",(X,Y,46.51),72.9,58.6,.65,mats["navy"],edge=.21)
    annulus("Chamfer",(X,Y,46.49),74.8,73.2,.38,mats["chrome"])
    origin=(X,Y,0)
    radial("Index scale",origin,60.4,46.865,range(0,360,3),(2.3,.31,.045),mats["ice"])
    radial("Major index",origin,62,46.89,range(0,360,15),(5.2,.45,.05),mats["shell"])
    for a in range(0,360,30):
        u=radians(a-90)
        label(str(a),(X+68.4*cos(u),Y+68.4*sin(u),46.875),4.3,mats["shell"],angles=(0,0,a))
    for a in (-90,0,90,180):
        u=radians(a)
        box("Alignment mark",(X+77*cos(u),Y+77*sin(u),40),(2.1,1.2,4),
            mats["blue"],.4).rotation_euler.z=u
    phantom()
    # Lift column and polished linear guides, positioned behind the imaging head.
    box("Column pedestal",(X,34,34),(98,71,19),mats["ice"],6)
    box("Column",(X,39,189),(68,51,310),mats["shell"],7.8)
    box("Column top seal",(X,39,341),(67,49,3.5),mats["navy"],1.6)
    box("Column cap",(X,39,347),(68,51,9),mats["ice"],4.4)
    box("Slide recess",(X,12,190),(54,5,280),mats["graphite"],2)
    box("Slide track",(X,8,190),(19,7,271),mats["rubber"],2)
    for dx in (-19,19):
        cylinder("Guide rod",(X+dx,7,191),4.25,272,mats["chrome"],.35)
        for z in (59,323):
            cylinder("Guide bearing",(X+dx,7,z),5.1,9,mats["alloy"],.38)
    for dx in (-1,1):
        box("Column stripe",(X+dx*33.9,40,185),(.68,13,285),mats["ice"],.28)
    box("Pier light",(X,11,334),(26,1.15,2.6),mats["on"],.48)
    # Cable to the rear connector. The loop to the travelling assembly deforms separately.
    wire("USB tether",[(X,64,49),(X,91,48),(X+18,135,12),(X+80,152,3.4),
                       (-63,177,3.4),(82,228,3.4),(182,230,3.4),(201,211,28),(206,176,108),
                       (205,151,161)],3.1,mats["graphite"])


def imaging_head(mats):
    assembly=empty("Lift",(X,Y,SURFACE))
    box("Moving carriage",(0,94,121),(85,23,63),mats["alloy"],5.8,assembly)
    box("Cantilever",(0,57,124),(58,85,36),mats["ice"],8.1,assembly)
    box("Arm trim",(0,60,125),(58.3,64,3.6),mats["blue"],1.75,assembly)
    box("Sleeve",(0,40,124),(69,45,57),mats["shell"],9,assembly)
    # A clear, hollow spacer is the only part that reaches the phantom.
    annulus("Contact plate",(0,0,1.3),23.5,15.4,2.6,mats["glass"],assembly,.64)
    annulus("Field stop",(0,0,2.69),18.91,15.47,.27,mats["navy"],assembly)
    radial("Field divisions",(0,0,0),16.23,2.84,range(0,360,3),
           (1.03,.11,.044),mats["ice"],assembly)
    radial("Field index",(0,0,0),16.92,2.85,range(0,360,15),
           (2.52,.155,.062),mats["shell"],assembly)
    turned("Acrylic spacer",(0,0,0),
           [(22,1.7),(22.3,3),(24.6,13.5),(25.3,17),(25.1,19),(21.1,19),
            (20.6,17.4),(18.9,3),(18.9,1.7)],mats["glass"],assembly)
    annulus("Lip",(0,0,3.3),22.54,22,.68,mats["chrome"],assembly)
    annulus("Light shield",(0,0,18.2),26,19.8,5,mats["navy"],assembly)
    annulus("Trim ring",(0,0,18.75),26.35,25.6,1.2,mats["chrome"],assembly)
    annulus("Illuminator",(0,0,21.7),25.4,13,2.3,mats["ring"],assembly)
    annulus("Lens hood",(0,0,25.1),13.5,10.5,10,mats["graphite"],assembly)
    cylinder("Objective",(0,0,28),10.8,4.9,mats["lens"],2.1,assembly)
    for i in range(8):
        a=i*pi/4
        cylinder("Emitter",(16*cos(a),16*sin(a),20.4),1.41,1.3,mats["ring"],.34,assembly)
    spot=softbox("Illumination",(0,0,17.9),(0,0,0),.013,23,23,(.91,.972,1.))
    spot.data.shape="DISK"
    spot.parent=assembly
    spot.data.spread=radians(107)
    spot.visible_glossy=False
    turned("Optical housing",(0,0,0),
           [(26,19.9),(26.7,20.3),(27.3,21),(28.7,26.4),(31.8,32),(32.1,36),
            (31.5,36.6),(11.6,36.6),(11.6,29),(25.3,20)],mats["alloy"],assembly)
    annulus("Ring window",(0,0,24.4),28.9,27,2.1,mats["led"],assembly)
    cylinder("Locking collar",(0,0,37.45),32.7,3.1,mats["navy"],.44,assembly)
    cylinder("Focus underlay",(0,0,50),34.2,23,mats["graphite"],1,assembly)
    annulus("Focus grip",(0,0,52.9),34.85,33.9,13.9,mats["rubber"],assembly,.38)
    radial("Grip ridges",(0,0,0),34.89,52.8,[k*2.5 for k in range(144)],
           (.76,.64,12.3),mats["rubber"],assembly)
    annulus("Engraved bezel",(0,0,42),34.43,34,6.6,mats["navy"],assembly)
    radial("Focus ticks",(0,0,0),34.45,40.5,range(0,360,3),(.1,.25,2.3),mats["ice"],assembly)
    radial("Focus index",(0,0,0),34.5,41.6,range(0,360,15),(.1,.38,4.5),mats["shell"],assembly)
    cylinder("Trim",(0,0,62.3),34.5,2.5,mats["chrome"],.31,assembly)
    cylinder("Reflector",(0,0,65.9),35.2,5.5,mats["blue"],.85,assembly)
    cylinder("Luminous ring",(0,0,69),35.3,2.8,mats["led"],.44,assembly)
    cylinder("Optical tube",(0,0,109.6),36.5,79.3,mats["shell"],3.2,assembly)
    cylinder("Tube seal",(0,0,149),35.8,3.5,mats["navy"],.44,assembly)
    cylinder("Dome",(0,0,161),36.45,22.5,mats["shell"],6.8,assembly)
    cylinder("Cap",(0,0,172.45),27.4,2,mats["ice"],.64,assembly)
    annulus("Cap rim",(0,0,173.5),24.5,23.5,.31,mats["steel"],assembly)
    cylinder("Connector",(0,0,177),9,8,mats["alloy"],1,assembly)
    cylinder("Strain relief",(0,0,185),6.6,12,mats["graphite"],1.5,assembly)
    for z in (183,186,189):
        cylinder("Reinforcement",(0,0,z),7.05,1.25,mats["rubber"],.24,assembly)
    for dx in (-1,1):
        dial=cylinder("Adjustment knob",(dx*39,42,124),19,14,mats["graphite"],2.3,assembly)
        dial.rotation_euler.y=pi/2
        for material,shift,r in [("alloy",47,15),("navy",48.2,10.5),("steel",49.25,4)]:
            face=cylinder("Adjustment cap",(dx*shift,42,124),r,1.6,mats[material],.58,assembly)
            face.rotation_euler.y=pi/2
    # Separated glyphs follow the exterior radius with no intersection.
    word="DermTriage"
    for i,glyph in enumerate(word):
        a=radians((i-(len(word)-1)*.5)*6.6-8)
        label(glyph,(36.55*sin(a),-36.55*cos(a),118.1),6.9,mats["navy"],assembly,
              (90,0,math.degrees(a)))
    for z,r,material,offset in [(96,7.2,"steel",36),(96,5.85,"blue",36.8),
                                (96,3,"on",37.7),(135,1.8,"led",36)]:
        button=cylinder("Capture switch",(0,-offset,z),r,1.45,mats[material],.46,assembly)
        button.rotation_euler.x=pi/2
    for d in (-1,1):
        for i in range(6):
            a=radians(d*(54+5*i))
            p=(36.33*sin(a),-36.33*cos(a),157)
            box("Vent",p,(1.45,1.46,8.5),mats["mark"],.68,assembly).rotation_euler.z=a
    cable=wire("Probe cable",[(X,Y,250),(X,Y,290),(X+14,-73,341),(X+18,-25,357),
                               (X+14,22,368),(X,39,360),(X,39,351)],3.9,mats["rubber"])
    cylinder("Column terminal",(X,39,353.1),9.5,5,mats["alloy"],1.3)
    cylinder("Cable boot",(X,39,357),6.2,8.7,mats["graphite"],1.2)
    return assembly,cable,spot


def screen_material(output):
    mat=bpy.data.materials.new("Display glass")
    mat.use_nodes=True
    tree=mat.node_tree
    panel=tree.nodes.new("ShaderNodeTexImage")
    panel.name="LCD"
    panel.interpolation="Linear"
    panel.extension="EXTEND"
    textures=[bpy.data.images.load(str(output/f"panel-{i}.png")) for i in range(1,8)]
    for image in textures:
        if tuple(image.size)!=(2880,1620):
            raise ValueError("Use 2880 x 1620 monitor textures")
    panel.image=textures[0]
    bs=tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value=(.003,.005,.008,1)
    bs.inputs["Roughness"].default_value=.31
    bs.inputs["Specular IOR Level"].default_value=.033
    bs.inputs["Emission Strength"].default_value=2.94
    contrast=tree.nodes.new("ShaderNodeGamma")
    contrast.inputs["Gamma"].default_value=1.27
    tree.links.new(panel.outputs["Color"],contrast.inputs["Color"])
    tree.links.new(contrast.outputs["Color"],bs.inputs["Emission Color"])
    return mat,panel,textures


SCREEN=(208,113,244)
AZIMUTH=radians(-14)


def monitor(output,mats):
    center=empty("Monitor",SCREEN)
    center.rotation_euler.z=AZIMUTH
    box("Monitor foot",(0,35,-240),(247,153,8),mats["alloy"],3.85,center)
    box("Foot",(0,37,-235),(236,144,4),mats["ice"],1.8,center)
    box("Stand",(0,37,-131),(68,28,215),mats["alloy"],9,center)
    box("Stand inset",(0,23,-147),(47,1.2,165),mats["ice"],.45,center)
    box("Mount",(0,26,-13),(121,50,138),mats["navy"],9,center)
    box("Back",(0,13,0),(499,22,288),mats["alloy"],9.5,center)
    box("Monitor frame",(0,1,0),(502,12,290),mats["graphite"],5.1,center)
    box("Edge",(0,-5.21,0),(496,2.4,283),mats["black"],1.18,center)
    surface,node,images=screen_material(output)
    bpy.ops.mesh.primitive_plane_add(size=1,location=m((0,-6.57,1.9)))
    lcd=bpy.context.object
    lcd.name="Active display"
    lcd.scale=(.48,.27,1)
    lcd.rotation_euler.x=pi/2
    shade_mesh(lcd,surface,center)
    label("D e r m T r i a g e",(0,-6.52,-138),4.9,mats["alloy"],center)
    box("Power LED",(227,-6.51,-138),(7,.24,1.3),mats["on"],.09,center)
    wire("Power cable",[(21,31,-46),(17,58,-88),(11,67,-170),(11,100,-203),
                        (11,130,-220),(11,141,-235),(11,141,-243)],2.5,mats["rubber"],center)
    cylinder("Cable port",(11,141,-243),19,3,mats["smoke"],.53,center)
    annulus("Cable collar",(11,141,-241.78),20.8,16.1,1.91,mats["alloy"],center)
    return node,images


def controls(mats):
    keys=empty("Keyboard",(111,-127,0))
    keys.rotation_euler.z=radians(-7)
    box("Keyboard body",(0,0,5),(293,113,9),mats["alloy"],4.2,keys)
    box("Key plate",(0,0,9.3),(287,108,2.2),mats["smoke"],1,keys)
    lines=[
        [("esc",1)]+[(f"F{i}",1) for i in range(1,13)]+[("",2)],
        [(s,1) for s in "~1234567890-="]+[("delete",2)],
        [("tab",1.5)]+[(s,1) for s in "QWERTYUIOP[]"]+[("",1.5)],
        [("caps",1.8)]+[(s,1) for s in "ASDFGHJKL;"]+[("enter",3.2)],
        [("shift",2.5)]+[(s,1) for s in "ZXCVBNM,./"]+[("shift",2.5)],
        [("ctrl",1.5),("fn",1),("alt",1.5),("",6),("alt",1),("",1),("",1),("",1),("",1)],
    ]
    for j,row in enumerate(lines):
        x=-140.25
        for key,width in row:
            y=43.2-17.3*j
            cx=x+9.35*width
            box("Keycap",(cx,y,12.1),(18.7*width-1.7,15.7,4.1),mats["key"],1.72,keys)
            if key:
                label(key,(cx,y,14.2),3.65,mats["mark"],keys,(0,0,0))
            x+=18.7*width
    mouse=empty("Mouse",(337,-123,0))
    mouse.rotation_euler.z=radians(-15)
    for h,rad,mat in [(8,(31,54,8),"graphite"),(12,(32,55,20),"shell")]:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64,ring_count=32,location=m((0,0,h)))
        obj=bpy.context.object
        obj.name="Mouse cover"
        for v in obj.data.vertices:
            v.co=m((v.co.x*rad[0],v.co.y*rad[1],max(-h,v.co.z*rad[2])))
        for poly in obj.data.polygons:
            poly.use_smooth=True
        shade_mesh(obj,mats[mat],mouse)
    wire("Mouse seam",[(0,7,31.99),(0,26,29.86),(0,41,25.33),(0,53,17.2)],.34,mats["smoke"],mouse)
    wheel=cylinder("Wheel",(0,24,28),6.9,5.8,mats["rubber"],1.2,mouse)
    wheel.rotation_euler.y=pi/2


def foliage(x,y,z,mats):
    turned("Planter",(x,y,z),[(47,0),(54,3),(67,102),(66.5,108),(62,109),
           (61,104),(48,12),(2,12),(2,0)],mats["ceramic"])
    cylinder("Potting mix",(x,y,z+97),60,4,mats["soil"],1)
    for index in range(29):
        a=index*2.4
        offset=31+(index%7)*12
        height=76+(index%6)*21-offset*.35
        width=6.5+2.1*(index%4)
        start=(x+18*cos(a),y+18*sin(a),z+96)
        stem=(x+(offset*.4)*cos(a),y+(offset*.4)*sin(a),z+107+height*.2)
        wire("Stem",[start,stem],1.25,mats["leaf"])
        points=[]
        faces=[]
        vein=[]
        for k in range(17):
            t=k/16
            reach=offset*(.78*t+.19*t*t)
            h=height*t-offset*.84*t*t
            turn=a+sin(index)*t*.46
            spine=(stem[0]+reach*cos(turn),stem[1]+reach*sin(turn),stem[2]+h)
            vein.append((spine[0],spine[1],spine[2]+.15))
            for u in (-1,0,1):
                w=u*width*sin(pi*t)**.65*(1.25-.55*t)
                points.append(m((spine[0]-w*sin(turn),spine[1]+w*cos(turn),
                                 spine[2]+.32*abs(w)+w*sin(2*pi*t+a)*.55)))
            if k:
                j=k*3
                faces.extend([(j-3,j-2,j+1,j),(j-2,j-1,j+2,j+1)])
        wire("Midrib",vein[:14:2],.23,mats["shoot"])
        mesh=bpy.data.meshes.new("Leaf")
        mesh.from_pydata(points,[],faces)
        mesh.update()
        for poly in mesh.polygons:
            poly.use_smooth=True
        obj=bpy.data.objects.new("Leaf",mesh)
        bpy.context.collection.objects.link(obj)
        shade_mesh(obj,mats["shoot" if index%3==0 else "leaf"])
        mod=obj.modifiers.new("Leaf surface","SUBSURF")
        mod.render_levels=2


def lab(mats):
    box("Quartz worktop",(0,-150,-24),(1900,984,48),mats["quartz"],9)
    box("Cabinet body",(0,-153,-272),(1820,900,455),mats["cabinet"],4)
    box("Backdrop",(0,1090,370),(4300,60,3100),mats["wall"],3)
    box("Sidewall",(1440,300,0),(60,3600,3000),mats["wall"],3)
    box("Rear counter",(0,773,76),(2890,529,39),mats["light"],6)
    box("Rear cabinets",(0,795,-270),(2880,510,656),mats["cabinet"],3)
    for i in range(-3,4):
        for j in range(3):
            box("Drawer",(i*432,535,-47-183*j),(428,13,179),mats["shell"],3)
            box("Pull",(i*432,524,2-183*j),(172,14,10),mats["alloy"],3)
        box("Storage",(i*432,888,779),(427,326,617),mats["shell"],6)
        box("Storage trim",(i*432,729,483),(422,12,7),mats["alloy"],2)
    window=box("Daylight aperture",(-1020,121,552),(20,1880,1900),mats["window"])
    window.visible_shadow=False
    for j in range(32):
        box("Shutter",(-946,121,-120+60*j),(55,1880,3),mats["shell"],1.3).rotation_euler.y=radians(12)
    box("Glazed return",(-723,1037,581),(860,24,1177),mats["window"])
    for i in range(18):
        box("Slat",(-723,994,11+50*i),(860,40,5),mats["ice"],1.2).rotation_euler.x=radians(31)
    for i in range(3):
        box("Mullion",(-990+i*346,976,507),(16,19,1200),mats["light"],3)
    for x,y,h,r,trim in [(-451,731,148,39,"blue"),(-355,796,196,35,"navy"),
                         (-267,711,118,28,"cyan"),(714,749,187,40,"blue"),(813,698,154,34,"ice")]:
        z=95.5
        cylinder("Supply bottle",(x,y,z+h*.455),r,.91*h,mats["ceramic"],13)
        cylinder("Neck",(x,y,z+h*.9),r*.54,16,mats["light"],2)
        cylinder("Lid",(x,y,z+h*.97),r*.6,17,mats[trim],2)
        radial("Lid texture",(x,y,z),r*.599,h*.97,range(0,360,5),(1.1,1,13),mats[trim])
        cylinder("Seal",(x,y,z+h*.97-9.7),r*.58,1.9,mats[trim],.33)
        cylinder("Label",(x,y,z+h*.51),r+.31,.41*h,mats["paper"],.3)
        cylinder("Band",(x,y,z+h*.695),r+.46,6,mats[trim],.16)
        cylinder("Band edge",(x,y,z+h*.34),r+.46,2,mats[trim],.16)
    foliage(-378,124,0,mats)
    # Physical rectangular lights create broad highlights on the objective and display bezel.
    softbox("Window key",(-750,-197,891),(-68,20,82),23,414,808,(1,.957,.872))
    softbox("Overhead strip",(351,412,719),(-150,-61,191),14,742,106,(.51,.735,1.))
    softbox("Front return",(331,-734,389),(-94,11,142),4.4,159,710,(.79,.886,1))
    softbox("Under cabinet light",(0,718,454),(20,838,110),2.4,1619,73,(.64,.79,1.))
    softbox("Left rim",(-514,403,386),(X,Y,109),4.8,95,480,(.53,.77,1.))
    sun=bpy.data.lights.new("Window sun","SUN")
    sun.energy=4.4
    sun.angle=radians(1.1)
    sun.color=(1,.869,.714)
    obj=bpy.data.objects.new("Sunlight",sun)
    bpy.context.collection.objects.link(obj)
    obj.location=m((-1470,220,903))
    point_at(obj,(0,0,50))


def pose_camera(cam,t,z):
    if t<PROBE_VIEW or t>=LIFT_START:
        q=(t+2.75 if t<PROBE_VIEW else t-LIFT_START)/6.
        a=ramp(q,0,1)
        eye=(-596+411*a,-1295+222*a,448+68*a)
        look=(39-10*a,1,161+5*a)
        focus=(-62,6,189)
        lens=45.1-5.9*a
        aperture=7.1
    elif t<5.25:
        a=(t-PROBE_VIEW)/2
        angle=radians(-141+33*a)
        dist=321-58*a
        eye=(X+dist*cos(angle),Y+dist*sin(angle),185-46*a)
        look=(X,Y,109-26*a)
        focus=(X,Y-11,78-14*a)
        lens=48
        aperture=10
    elif t<FIELD_VIEW:
        a=(t-5.25)/2.375
        angle=radians(-67-17*a)
        dist=254-32*a
        eye=(X+dist*cos(angle),Y+dist*sin(angle),89+19*a)
        look=(X,Y,80-10*a)
        focus=(X,Y-9-11*a,z+4)
        lens=65
        aperture=12
    elif t<SCREEN_TIMES[0]:
        a=ramp(t,FIELD_VIEW,SCREEN_TIMES[0])
        eye=(X,Y,SURFACE+25.1)
        look=(X,Y,SURFACE)
        focus=(X,Y,SURFACE+2.65*(1-ramp(t,FIELD_VIEW,8.49)))
        lens=11.3+12.7*a
        aperture=18
    else:
        a=1-(1-(t-SCREEN_TIMES[0])/5.625)**2
        depth=934-124*a
        offset=-202+199*a
        eye=(SCREEN[0]+sin(AZIMUTH)*depth+cos(AZIMUTH)*offset,
             SCREEN[1]-cos(AZIMUTH)*depth+sin(AZIMUTH)*offset,SCREEN[2]+77-62*a)
        look=(SCREEN[0]-32*(1-a),SCREEN[1],SCREEN[2]+1.9)
        focus=(SCREEN[0],SCREEN[1]-7,SCREEN[2])
        lens=51+1.9*a
        aperture=7.1
    cam.location=m(eye)
    point_at(cam,look)
    cam.data.lens=lens
    cam.data.dof.use_dof=True
    cam.data.dof.aperture_fstop=aperture
    cam.data.dof.aperture_blades=9
    cam.data.dof.focus_distance=(m(focus)-cam.location).length


def pose(t,cam,head,cable,lamp,lcd,panels,mats):
    state=state_at(t)
    travel=state.travel
    z=SURFACE+state.gap_mm
    if z<SURFACE or z>SURFACE+TRAVEL_MM:
        raise ValueError("Probe outside permitted travel")
    head.location.z=z*MM
    # The visible cable runs from the travelling probe to the column guide.
    curve=cable.data.splines[0].bezier_points
    curve[0].co=m((X,Y,z+189))
    curve[1].co=m((X,Y,z+211))
    curve[2].co=m((X-18-51*travel,-79,z+252))
    curve[3].co=m((X-43-39*travel,-19,409-16*travel))
    curve[4].co=m((X-10,28,395-15*travel))
    light=ramp(t,3.4,4.35)-ramp(t,SCREEN_TIMES[0],9.875)
    lamp.data.energy=.0002+light*(.009+.133*(1-travel))
    mats["ring"].node_tree.nodes["Light"].inputs["Strength"].default_value=.3+3.65*light
    mats["led"].node_tree.nodes["Light"].inputs["Strength"].default_value=.94+3.2*light
    lcd.image=panels[state.panel]
    pose_camera(cam,t,z)


def render_station(scene,args):
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value=.115
    scene.view_settings.exposure=-.83
    scene.cycles.denoising_use_gpu=(args.device!="CPU")
    scene.render.threads_mode="FIXED"
    scene.render.threads=6
    mats=polymers()
    cam=camera(scene)
    base(mats)
    head,cable,lamp=imaging_head(mats)
    lcd,panels=monitor(args.output,mats)
    controls(mats)
    lab(mats)
    if not 1<=args.start<=args.end<=END:
        raise ValueError("Invalid frame range")
    if args.mode=="preview":
        frames=args.frames
        width=960
    elif args.mode=="still":
        frames=args.frames
        width=2880
    else:
        frames=range(args.start,args.end+1)
        width=1920
    scene.render.resolution_x=width
    scene.render.resolution_y=width*9//16
    target=args.output/args.mode
    target.mkdir(exist_ok=True)
    for frame in frames:
        if not 1<=frame<=END:
            raise ValueError("Invalid frame number")
        scene.frame_set(frame)
        pose((frame-1)/FPS,cam,head,cable,lamp,lcd,panels,mats)
        bpy.context.view_layer.update()
        scene.render.filepath=str(target/f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["capture","preview","still","movie"])
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=["CPU","CUDA","OPTIX"],default="OPTIX")
    parser.add_argument("--samples",type=int,default=32)
    parser.add_argument("--start",type=int,default=1)
    parser.add_argument("--end",type=int,default=END)
    parser.add_argument("--frames",type=int,nargs="+",default=[1,90,125,151,181,186,226,239,316,390,432])
    args=parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    args.output=args.output.resolve()
    args.output.mkdir(exist_ok=True,parents=True)
    scene=setup(args.device,args.samples)
    if args.mode=="capture":
        render_phantom(scene,args.output)
    else:
        render_station(scene,args)


if __name__ == "__main__":
    main()
