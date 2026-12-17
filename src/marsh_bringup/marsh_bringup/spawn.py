import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
import time

from ament_index_python.packages import get_package_share_directory


def fix_fluid_added_mass(sdf_text):
    if "<fluid_added_mass" not in sdf_text:
        return sdf_text, []
    fixed = []

    def fix_link(m):
        link = m.group(0)
        am = re.search(r"\s*<fluid_added_mass>.*?</fluid_added_mass>", link, re.S)
        if not am:
            return link
        inertial = re.search(r"<inertial>.*?</inertial>", link, re.S)
        if inertial and inertial.start() <= am.start() < inertial.end():
            return link
        block = am.group(0).strip()
        link = link[:am.start()] + link[am.end():]
        if re.search(r"</inertial>", link):
            link = link.replace("</inertial>", block + "</inertial>", 1)
        else:
            link = re.sub(r"(<link[^>]*>)", r"\1<inertial>" + block.replace("\\", "\\\\") + "</inertial>", link, count=1)
        name = re.search(r"<link name=['\"]([^'\"]+)", link)
        fixed.append(name.group(1) if name else "?")
        return link

    out = re.sub(r"<link name=[^>]*>.*?</link>", fix_link, sdf_text, flags=re.S)
    return out, fixed


def set_hull_friction(sdf_text, mu):
    fric = f"<friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction>"

    def fix(m):
        blk = m.group(0)
        if "<surface" not in blk:
            return blk.replace("</collision>", f"<surface>{fric}</surface></collision>")
        if "<friction" in blk:
            return re.sub(r"<friction\s*/>|<friction>.*?</friction>", fric, blk, count=1, flags=re.S)
        return blk.replace("</surface>", f"{fric}</surface>", 1)
    return re.sub(r"<collision name=['\"][^'\"]*pontoon[^'\"]*['\"]>.*?</collision>", fix, sdf_text, flags=re.S)


def urdf_to_sdf(urdf_text):
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f:
        f.write(urdf_text)
        path = f.name
    try:
        out = subprocess.run(["gz", "sdf", "-p", path], capture_output=True, text=True)
    finally:
        os.unlink(path)
    if out.returncode != 0 or "<sdf" not in out.stdout:
        raise RuntimeError(f"URDF to SDF conversion failed: {out.stderr.strip()[-2000:]}")
    return out.stdout


LIDAR_SENSOR = """<sensor name="lidar" type="gpu_lidar">
  <pose>{x} 0 {z} 0 0 0</pose><topic>/blueboat/lidar</topic><update_rate>{hz}</update_rate><always_on>true</always_on>
  <lidar>
    <scan><horizontal><samples>{n}</samples><resolution>1</resolution><min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal>{vertical}</scan>
    <range><min>0.1</min><max>{rng}</max><resolution>0.01</resolution></range>
  </lidar>
</sensor>"""


def add_lidar(sdf_text, x=0.5, z=0.335, hz=10, n=720, rng=30.0, layers=16, down_min=-32.0, down_max=-2.0):
    """3D lidar: `layers` beams per azimuth, angled down_min..down_max degrees (negative = down). layers=1 gives a flat 2D scan."""
    vertical = '' if layers <= 1 else (f'<vertical><samples>{layers}</samples><resolution>1</resolution>'
                                       f'<min_angle>{math.radians(down_min):.5f}</min_angle><max_angle>{math.radians(down_max):.5f}</max_angle></vertical>')
    sensor = LIDAR_SENSOR.format(x=x, z=z, hz=hz, n=n, rng=rng, vertical=vertical)
    return sdf_text.replace("</link>", sensor + "</link>", 1)


def boat_sdf(friction=0.1, lidar=True, lidar_z=0.335, lidar_layers=16):
    import xacro
    path = os.path.join(get_package_share_directory('blueboat_sim'), 'urdf', 'blueboat_sim.xacro')
    urdf = xacro.process_file(path, mappings={'namespace': 'blueboat', 'physics': 'wr2'}).toxml()
    sdf, _ = fix_fluid_added_mass(urdf_to_sdf(urdf))
    sdf = set_hull_friction(sdf, friction)
    return add_lidar(sdf, z=lidar_z, layers=lidar_layers) if lidar else sdf


def drone_sdf(cam_w=640, cam_h=480, cam_hz=5):
    txt = open(os.path.join(get_package_share_directory('marsh_bringup'), 'models', 'quadcopter', 'model.sdf')).read()
    txt = re.sub(r'<width>\d+</width>', '<width>%d</width>' % cam_w, txt)
    txt = re.sub(r'<height>\d+</height>', '<height>%d</height>' % cam_h, txt)
    return re.sub(r'<update_rate>[\d.]+</update_rate>', '<update_rate>%s</update_rate>' % cam_hz, txt)


def create(world, sdf, name, x, y, z, yaw=0.0, timeout=180.0):
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.entity_factory_pb2 import EntityFactory
    from gz.transport13 import Node
    req = EntityFactory()
    req.sdf, req.name = sdf, name
    req.pose.position.x, req.pose.position.y, req.pose.position.z = x, y, z
    req.pose.orientation.z, req.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    node, t_end = Node(), time.time() + timeout
    while time.time() < t_end:
        ok, rep = node.request(f'/world/{world}/create', req, EntityFactory, Boolean, 3000)
        if ok and rep.data:
            return True
        time.sleep(1.0)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['boat', 'drone'])
    ap.add_argument('--x', type=float, default=0.0)
    ap.add_argument('--y', type=float, default=0.0)
    ap.add_argument('--z', type=float, default=None)
    ap.add_argument('--yaw', type=float, default=0.0)
    ap.add_argument('--world', default='marsh')
    ap.add_argument('--friction', type=float, default=0.1, help='boat hull contact friction')
    ap.add_argument('--lidar-z', type=float, default=0.335, help='lidar height relative to boat base_link; the waterline is about 0.165 m below base_link, so 0.335 is 0.5 m above the water')
    ap.add_argument('--lidar-layers', type=int, default=16, help='vertical beams (1 = flat 2D scan)')
    ap.add_argument('--cam-w', type=int, default=640)
    ap.add_argument('--cam-h', type=int, default=480)
    ap.add_argument('--cam-hz', type=float, default=5)
    a, _ros_args = ap.parse_known_args()
    if a.what == 'boat':
        ok = create(a.world, boat_sdf(a.friction, lidar_z=a.lidar_z, lidar_layers=a.lidar_layers), 'blueboat', a.x, a.y, 0.16 if a.z is None else a.z, a.yaw)
    else:
        ok = create(a.world, drone_sdf(a.cam_w, a.cam_h, a.cam_hz), 'drone', a.x, a.y, 15.0 if a.z is None else a.z, a.yaw)
    print(('spawned %s' % a.what) if ok else 'could not spawn %s: is the world running?' % a.what)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
