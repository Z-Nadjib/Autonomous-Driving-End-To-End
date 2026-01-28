# ! coding: utf8

"""
Dilate un chemin en entree et le publie.

Abonnements:
    - in_path (nav_msgs/Path): Le chemin a dilater

Publications:
    - out_path (nav_msgs/Path): Le chemin dilate

Parametres:
    - offset (float): Le decalage pour dilater le chemin
"""

# Standard imports
import sys
import math

# External imports
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from nav_msgs.msg import Path


class PathDilater(Node):
    """
    Dilate un chemin d entree par le decalage donne. La dilatation est effectuee
    en decalant les sommets le long de la normale du chemin par le decalage donne.
    """

    def __init__(self, world_file_path):
        super().__init__("path_dilater")
        self.declare_parameter("offset", 2.0)
        self.path_publisher = self.create_publisher(Path, "out_path", 1)
        self.path_subscriber = self.create_subscription(
            Path, "in_path", self.on_path, 1
        )

    def on_path(self, msg: Path):
        """
        Dilate le chemin par le decalage donne et publie le chemin dilate
        """
        # Lecture du decalage de dilatation
        dilation_offset = self.get_parameter("offset").value

        # Extraction des poses du chemin publie
        path = [pstamped.pose.position for pstamped in msg.poses]

        # Dilatation du chemin
        previous_point = None
        new_positions = []
        for p in path:
            # Calcul du vecteur normalise du point precedent au point actuel
            if previous_point is None:
                previous_point = p
                continue
            dp = (p.x - previous_point.x, p.y - previous_point.y)
            norm_dp = math.sqrt(dp[0] ** 2 + dp[1] ** 2)
            orth_dp = (dp[1] / norm_dp, -dp[0] / norm_dp)

            dilated_point = (
                p.x + dilation_offset * orth_dp[0],
                p.y + dilation_offset * orth_dp[1],
                p.z,
            )
            new_positions.append(dilated_point)
            previous_point = p

        # Publication du chemin dilate
        dilated_path = Path()
        dilated_path.header = msg.header
        dilated_path.poses = [
            PoseStamped(
                header=msg.header,
                pose=Pose(
                    position=Point(x=x, y=y, z=z),
                    orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                ),
            )
            for x, y, z in new_positions
        ]
        self.path_publisher.publish(dilated_path)


def main(args=None):
    """Instanciation du noeud et de la classe."""
    rclpy.init(args=args)

    # Recupere le fichier monde a parser pour publier le chemin de la route
    world_file = sys.argv[1]

    # Creation du noeud
    path_dilater = PathDilater(world_file)

    try:
        rclpy.spin(path_dilater)
    except KeyboardInterrupt:
        pass

    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
