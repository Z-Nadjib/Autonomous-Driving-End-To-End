# ! coding: utf8

"""
This node computes the traveled distance of the robot along a path. 
The distance is computed from the projected position of the robot on the path

Subscriptions:
    - /road_path (nav_msgs/Path): The path to follow

Publications:
    - /traveled_distance (std_msgs/Float64): The traveled distance along the path
    - /closest_point (visualization_msgs/Marker): Debug marker for the projection

Parameters:
    - base_frame (string): The frame of the robot
"""

# External imports
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from nav_msgs.msg import Path
from visualization_msgs.msg import Marker
from tf2_ros.transform_listener import TransformListener
from tf2_ros.buffer import Buffer
from tf2_ros import LookupException

import numpy as np


class TraveledDistance(Node):
    """
    ce noeud sert a calculer combien de metres la voiture a vraiment parcouru sur la piste
    on projette la position de la voiture sur la ligne centrale pour eviter de compter les ecarts lateraux comme de la distance
    """

    def __init__(self):
        super().__init__("traveled_distance")

        # on definit quel est le nom du repere de la voiture souvent c est base_link ou prius
        self.declare_parameter("base_frame", "base_link")

        # on prepare les outils pour ecouter les transformations tf
        # ca nous servira a savoir ou est la voiture par rapport a la piste
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self.last_s = None  # on garde en memoire ou on etait avant sur la piste en pourcentage
        self.last_proj = None # pour le calcul de distance euclidienne
        self.total_traveled_distance = 0.0 # compteur total de distance en metres
        self.total_path_length = 0.0 # longueur totale d un tour de piste
        
        # ici on prepare les publishers pour envoyer la distance calculee
        # et aussi un petit marqueur visuel pour rviz
        self.pub_dist = self.create_publisher(Float64, "/traveled_distance", 10)
        self.pub_marker = self.create_publisher(Marker, "/closest_point", 1)

        # on s abonne au chemin de la route pour connaitre le circuit
        self.path_sub = self.create_subscription(
            Path, 
            "/road_path", 
            self.dist_callback, 
            1
        )

    def dist_callback(self, path_msg: Path):
        """Callback to compute the traveled distance along the path."""

        # on transforme la liste des points du message ros en un tableau numpy
        # c est plus facile pour faire des maths apres
        path = [
            np.array([pstamped.pose.position.x, pstamped.pose.position.y])
            for pstamped in path_msg.poses
        ]
        
        # securite si le chemin est trop court on peut rien faire
        if len(path) < 2:
            return

        path_frame = path_msg.header.frame_id

        # on recupere le nom du frame de la voiture qu on a configure au debut
        base_frame = self.get_parameter("base_frame").get_parameter_value().string_value

        try:
            # on demande a tf la position exacte de la voiture par rapport au repere du chemin
            # c est magique ca gere tous les changements de reperes pour nous
            trans = self._tf_buffer.lookup_transform(
                path_frame, base_frame, rclpy.time.Time()
            )
            car_position = np.array(
                [trans.transform.translation.x, trans.transform.translation.y]
            )
        except LookupException:
            # si tf n est pas encore pret on abandonne pour cette fois
            return

        # on va calculer la longueur de chaque petit bout de ligne droite du circuit
        # si le circuit ne change pas on pourrait le faire qu une fois pour optimiser
        segments = []
        for i in range(len(path)):
            p1 = path[i]
            p2 = path[(i + 1) % len(path)] # l astuce du modulo sert a relier le dernier point au premier pour boucler
            segments.append((p1, p2))
            
        segment_lengths = [np.linalg.norm(p2 - p1) for p1, p2 in segments]
        # on somme tout pour avoir la longueur d un tour complet
        self.total_path_length = sum(segment_lengths)
        
        if self.total_path_length == 0:
            self.get_logger().warn("Chemin vide ou longueur nulle !")
            return

        # maintenant on cherche ou est la voiture sur le circuit
        # on va tester chaque segment pour voir lequel est le plus proche
        min_dist = float('inf')
        best_proj = None
        current_cumulative_length = 0.0
        best_s_unnormalized = 0.0

        for i, (p1, p2) in enumerate(segments):
            seg_len = segment_lengths[i]
            if seg_len == 0:
                continue

            # petits vecteurs pour projeter le point voiture sur la droite du segment
            v = p2 - p1
            w = car_position - p1
            
            # on projette et on clamp t entre 0 et 1 pour rester sur le segment
            t = np.dot(w, v) / (seg_len * seg_len)
            t = max(0.0, min(1.0, t))
            
            # point projete reel sur le segment
            proj = p1 + t * v
            dist = np.linalg.norm(car_position - proj)
            
            # si on a trouve un point plus proche que les precedents on le garde
            if dist < min_dist:
                min_dist = dist
                best_proj = proj
                # on calcule a quelle distance on est depuis la ligne de depart
                best_s_unnormalized = current_cumulative_length + t * seg_len
            
            # on avance dans le compteur de distance du circuit
            current_cumulative_length += seg_len

        if best_proj is None:
            self.get_logger().warn("Aucune projection valide trouvee sur le circuit.")
            return
            
        # on normalise s entre 0 et 1 (0  depart, 1  arrivee/depart)
        current_s = best_s_unnormalized / self.total_path_length
        
        # Nouvelle logique : on accumule la distance euclidienne entre les projections successives
        # C'est plus robuste que le 's' coordonnee qui peut sauter ou mal boucler
        if self.last_proj is not None:
            # Distance entre la projection precedente et l'actuelle
            step_dist = np.linalg.norm(best_proj - self.last_proj)
            
            # Filtre : si le saut est trop grand (ex: erreur de projection), on ignore
            # Si on avance normalement (ex: < 1.0m en 0.1s > 36km/h, c'est large)
            if step_dist < 2.0: 
                self.total_traveled_distance += step_dist
                
                # Log debug
                # if self.total_traveled_distance % 1.0 < step_dist:
                # self.get_logger().info(f"Avance: +{step_dist:.3f}m | Total: {self.total_traveled_distance:.2f}m")
            else:
                self.get_logger().warn(f"Saut suspect detecte: {step_dist:.2f}m (ignore)")
        
        self.last_proj = best_proj

        # on envoie le resultat
        msg = Float64()
        msg.data = self.total_traveled_distance
        self.pub_dist.publish(msg)
        
        # et on affiche la petite sphere verte dans rviz pour voir ou le code pense qu on est
        marker = Marker()
        marker.header.frame_id = path_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = best_proj[0]
        marker.pose.position.y = best_proj[1]
        marker.pose.position.z = 0.5 # un peu en hauteur pour pas etre cache par la route
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.5
        marker.scale.y = 0.5
        marker.scale.z = 0.5
        marker.color.a = 1.0
        marker.color.r = 0.0
        marker.color.g = 1.0 # vert
        marker.color.b = 0.0
        self.pub_marker.publish(marker)


def main(args=None):
    """Instantiation node and class."""
    rclpy.init(args=args)

    traveled_distance = TraveledDistance()

    try:
        rclpy.spin(traveled_distance)
    except KeyboardInterrupt:
        pass

    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
