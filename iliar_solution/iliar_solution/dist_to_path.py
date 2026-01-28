"""
calcul de la distance entre le robot et la trajectoire

abonnements:
    - /path (nav_msgs/Path): la trajectoire a suivre

publications:
    - /dist_to_path (std_msgs/Float64): la distance calculee

parametres:
    - base_frame (str): le repere de base du robot
"""

import sys

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from nav_msgs.msg import Path
from tf2_ros.transform_listener import TransformListener
from tf2_ros.buffer import Buffer
from tf2_ros import LookupException
import numpy as np

import geom2d

# class principale qui calcule la distance geometrique entre le robot et la route

class DistToPath(Node):

    def __init__(self):
        # initialisation du noeud avec le nom dist_to_path
        super().__init__("dist_to_path")

        # declaration des parametres ros
        # base_frame est le nom du repere du robot par ex prius
        # signed_distance determine si on veut une distance signee gauche droite ou absolue
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("signed_distance", False)
        # Offset a soustraire du calcul (ex: 3.75 pour viser le centre d une voie laterale)
        self.declare_parameter("offset", 0.0)
        # Mode automatique : detecte la voie standard la plus proche (3.75, 0.0, 3.75)
        self.declare_parameter("auto_lane", True)

        # initialisation des outils de transformation tf
        # le buffer stocke l historique des positions
        # le listener ecoute les transformations sur le reseau
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        # abonnements et publications
        # on ecoute la route sur road_path et on publie la distance sur dist_to_path
        self.path_sub = self.create_subscription(Path, "/road_path", self.dist_callback, 10)
        self.dist_pub = self.create_publisher(Float64, "/dist_to_path", 10)

        self.get_logger().info("DistToPath geom2d : Correction de l ordre des points active.")

    # fonction appelee a chaque fois qu on recoit le chemin
    def dist_callback(self, msg):
        # extraction des donnees
        # on recupere la liste des points du chemin
        # on recupere les noms des reperes et les parametres
        path = [pstamped.pose for pstamped in msg.poses]
        path_frame = msg.header.frame_id
        base_frame = self.get_parameter("base_frame").value
        signed_distance = self.get_parameter("signed_distance").value

        # localisation du robot
        # on demande a tf ou se trouve le robot par rapport au repere du chemin
        try:
            trans = self._tf_buffer.lookup_transform(
                path_frame, base_frame, rclpy.time.Time()
            )
            object_position = trans.transform.translation
        except LookupException:
            return

        # fonction lambda pour calculer la distance au carre entre deux points
        fdist = lambda posa, posb: (posa.x - posb.x)**2 + (posa.y - posb.y)**2 + (posa.z - posb.z)**2

        # trouver l index du point le plus proche
        # on parcourt tous les points du chemin pour trouver celui qui est le plus pres du robot
        min_dist_2 = sys.float_info.max
        min_idx = 0
        for i, pose in enumerate(path):
            dist_2 = fdist(pose.position, object_position)
            if dist_2 < min_dist_2:
                min_dist_2 = dist_2
                min_idx = i

        # recuperation du point candidat
        closest_point = path[min_idx].position
        
        # gestion des index circulaires
        # on identifie le point precedent et le point suivant en gerant la boucle du circuit
        prev_idx = min_idx - 1 if min_idx != 0 else len(path) - 1
        next_idx = min_idx + 1 if min_idx != len(path) - 1 else 0
        
        prev_point = path[prev_idx].position
        next_point = path[next_idx].position
        
        # selection du bon segment de route
        # on determine si on est entre le point precedent et l actuel ou entre l actuel et le suivant
        # le but est de toujours avoir un vecteur oriente vers l avant de la course
        if fdist(prev_point, object_position) < fdist(next_point, object_position):
            # le deuxieme point le plus proche est derriere nous
            # pour garder le vecteur vers l avant le segment doit etre prev vers closest
            p1_ros = prev_point
            p2_ros = closest_point
        else:
            # le deuxieme point le plus proche est devant nous
            # le segment est closest vers next
            p1_ros = closest_point
            p2_ros = next_point

        # conversion vers numpy
        # preparation des coordonnees pour la librairie geometrique
        p1_array = np.array([p1_ros.x, p1_ros.y])
        p2_array = np.array([p2_ros.x, p2_ros.y])
        car_array = np.array([object_position.x, object_position.y])

        # creation du segment geometrique
        tangent_to_path = geom2d.Segment(p1_array, p2_array)
        
        # calcul de la direction avant
        # si on veut une distance signee on calcule le vecteur directeur du segment
        forward_dir = None
        if signed_distance:
            # le vecteur p1 vers p2 pointe maintenant toujours vers l avant de la route
            forward_dir = p2_array - p1_array

        # calcul final de la distance
        # appel a la librairie geom2d pour calculer la distance point ligne
        try:
            distance = geom2d.distance_point_line(
                point=car_array, 
                segment=tangent_to_path, 
                forward_direction=forward_dir
            )
        except Exception:
            return

        # gestion de la valeur absolue
        # si on ne veut pas de signe on prend la valeur absolue
        if not signed_distance:
            distance = abs(distance)
        
        # Soustraction de l offset
        # Si auto_lane est active, on detecte la voie la plus proche
        auto_lane = self.get_parameter("auto_lane").value
        offset = self.get_parameter("offset").value

        if auto_lane:
            # Voies standards : Droite (3.75), Centre (0.0), Gauche (+3.75)
            standard_lanes = [-3.75, 0.0, 3.75]
            # On trouve l offset standard le plus proche de la distance actuelle
            # (distance contient la distance signee brute par rapport au centre)
            closest_lane_offset = min(standard_lanes, key=lambda x: abs(distance - x))
            
            # On ajuste la distance par rapport a cette voie
            distance -= closest_lane_offset
            
            # Debug info (optionnel, pour verifier)
            # self.get_logger().info(f"AutoLane: Raw{distance+closest_lane_offset:.2f}, Lane{closest_lane_offset}, CTE{distance:.2f}")
        else:
            # Mode manuel classique
            distance -= offset

        # publication du resultat
        # creation du message float64 et envoi sur le topic
        msg_dist = Float64()
        msg_dist.data = float(distance)
        self.dist_pub.publish(msg_dist)

def main(args=None):
    # initialisation de ros et lancement du noeud
    rclpy.init(args=args)
    node = DistToPath()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()

if __name__ == "__main__":
    main()