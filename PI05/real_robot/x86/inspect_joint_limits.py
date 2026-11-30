
#!/usr/bin/env python3

import xml.etree.ElementTree as ET

URDF_PATH = (
    "/home/ubuntu/ros2ws/install/tiangong_description/"
    "share/tiangong_description/urdf/tiangong2_EVT_V2.urdf"
)


def main():
    root = ET.parse(URDF_PATH).getroot()

    print("TienKung Robot Joint Limits")
    print("=" * 100)

    for joint in root.findall("joint"):
        name = joint.get("name")
        limit = joint.find("limit")

        if limit is not None:
            print(name, limit.attrib)


if __name__ == "__main__":
    main()
