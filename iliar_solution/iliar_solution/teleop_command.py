
''' Teleop Node pour la teleoperation d'un vehicule via une manette.
    Ce noeud ROS2 recoit les entrees d'une manette (via le topic /joy) et publie les commandes 
    de direction, de gaz, de frein et de boite de vitesse.
    Les parametres permettent de configurer les valeurs max de direction, 
    de gaz et de frein, ainsi que les indices des axes et boutons de la manette.
    La methode joy_cb traite les messages recus de la manette, calcule les commandes 
    en fonction des entrees et publie les commandes.
'''


import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import Float64, UInt8, Float64MultiArray
from nav_msgs.msg import Odometry
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from scipy.spatial.transform import Rotation as R
import math
import numpy as np
from enum import IntEnum


#  class pour les modes de boite de vitesse 
#  0 pour la premiere vitesse heureusment c'est une automatique , 1 pour la marche arriere

class Gear(IntEnum):
    DRIVE = 0
    REVERSE = 1

# la classe principale du noeud de teleoperation 

class TeleopNode(Node):

    # noeud ros2 pour la teleoperation d'un vehicule via une manette.
    # dans cette class on initialise les parametres, les abonnements et les publications.
    # les parametres permettent de configurer les valeurs max de direction, de gaz et de frein, ainsi que les indices des axes et boutons de la manette.
    # la partie pub/sub permet de recevoir les messages de la manette et de publier les commandes de direction, de gaz, de frein et de boite de vitesse.
    # la methode joy_cb traite les messages recus de la manette, calcule les commandes en fonction des entrees et publie les commandes.

    def __init__(self):
        # on fait heriter de la classe node et on initialise le noeud avec le nom 'teleop_command'
        super().__init__('teleop_command')

        # dans cette partie on declare les parametres
        # c'est plus pratique de passer les parametres comme arguments 
        # que lancer un colcon build a chaque fois qu'on veut changer 
        # une valeur (temoignage personnel)
        
        # max_steer : angle max de direction
        # max_throttle : valeur max de gaz
        # max_brake : valeur max de frein

        self.declare_parameter('max_steer', 2.2)
        self.declare_parameter('max_throttle', 0.2)
        self.declare_parameter('max_brake', 5000.0)

        # axis_steering : index de l'axe de direction sur la manette (horizontal)
        # axis_throttle : index de l'axe de gaz/frein sur la manette (vertical)
        # button_deadman : index du bouton de securite (deadman) ici on a choisi 0 = a (xbox manette)
        # button_gear_drive : index du bouton pour passer en mode drive (3 = y)
        # button_gear_reverse : index du bouton pour passer en mode reverse (1 = b)

        self.declare_parameter('axis_steering', 0)
        self.declare_parameter('axis_throttle', 1)
        self.declare_parameter('button_deadman', 0)
        self.declare_parameter('button_gear_drive', 3)
        self.declare_parameter('button_gear_reverse', 1)

        # on recupere les valeurs des parametres si c'est defini par l'utilisateur sinon par defaut

        self.max_steer = self.get_parameter('max_steer').value # parametre par defaut 12
        self.max_throttle = self.get_parameter('max_throttle').value # parametre par defaut 1
        self.max_brake = self.get_parameter('max_brake').value # parametre par defaut 8000

        self.idx_steer = self.get_parameter('axis_steering').value # parametre par defaut 0 , horizontal
        self.idx_throt = self.get_parameter('axis_throttle').value # parametre par defaut 1 , vertical
        self.idx_deadman = self.get_parameter('button_deadman').value # le boutton a 
        self.idx_drive = self.get_parameter('button_gear_drive').value # le boutton y
        self.idx_reverse = self.get_parameter('button_gear_reverse').value # le boutton b

        # dans cette partie on initialise les abonnements et les publications
        # on s'abonne au topic /joy pour recevoir les messages de type joy (manette)
        # on publie les commandes de direction, de gaz, de frein et de boite de vitesse
        # create_subscription/publisher(msg_type, topic_name, callback, qos)
        #    msg_type : type de message 
        #    topic_name : nom du topic
        #    callback : fonction de rappel pour traiter les messages recus
        #    qos : qualite de service taille de la file d'attente
        
        self.joy_sub = self.create_subscription(Joy, '/joy', self.joy_cb, 10) 
        self.pub_steer = self.create_publisher(Float64, '/audibot/steering_cmd', 10)
        self.pub_throt = self.create_publisher(Float64, '/audibot/throttle_cmd', 10)
        self.pub_brake = self.create_publisher(Float64, '/audibot/brake_cmd', 10)
        self.pub_gear = self.create_publisher(UInt8, '/audibot/gear_cmd', 10)
        self.pub_telemetry = self.create_publisher(Float64MultiArray, "/telemetry", 10)

        # --- TELEMETRY SUBSCRIPTIONS ---
        self.current_speed = 0.0
        self.current_dist = 3.5
        
        self.sub_odom = self.create_subscription(Odometry, "/audibot/odom", self.odom_cb, 10)
        self.sub_dist = self.create_subscription(Float64, "/dist_to_path", self.dist_cb, 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # etat interne de la boite de vitesse
        self.current_gear = Gear.DRIVE

        # notre noeud est pret on peut briser des arbres maintenant c'est aussi un temoignage aussi
        self.get_logger().info("TeleopNode pret.")
        
    def odom_cb(self, msg):
        self.current_speed = msg.twist.twist.linear.x

    def dist_cb(self, msg):
        self.current_dist = msg.data

    def get_robot_pose(self):
        try:
            trans = self.tf_buffer.lookup_transform("world", "prius", rclpy.time.Time())
            x = trans.transform.translation.x
            y = trans.transform.translation.y
            q = trans.transform.rotation
            rot = R.from_quat([q.x, q.y, q.z, q.w])
            yaw = rot.as_euler('xyz')[2]
            return x, y, yaw
        except: return 0.0, 0.0, 0.0

    # la fonction joy callback
    def joy_cb(self, msg: Joy):

        # dans cette fonction on traite les messages recus de la manette
        # dans la ligne create subscription on a defini que les messages recus sont de type joy 
        # et on les recoit en parametre msg et ils seront traites par cette fonction
        # son role est de calculer les commandes en fonction des entrees de la manette
        # et de publier les commandes sur les topics appropries

        # securite basique : verification de la taille des tableaux axes et buttons
        if len(msg.axes) <= self.idx_throt or len(msg.buttons) <= self.idx_deadman:
            return

        # dans  cette partie on fait de la gestion de la boite de vitesse
        # si le bouton de drive est appuye on passe en mode drive
        # si le bouton de reverse est appuye on passe en mode reverse
        # if boutton y = appuye : on est en mode drive
        # elif boutton b = appuye : on est en mode reverse

        if msg.buttons[self.idx_drive] == 1:
            self.current_gear = Gear.DRIVE
            self.get_logger().info("Mode: DRIVE")
        elif msg.buttons[self.idx_reverse] == 1:
            self.current_gear = Gear.REVERSE
            self.get_logger().info("Mode: REVERSE")

        # dans cette partie on calcule les commandes de direction, de gaz, de frein et de boite de vitesse
        # on cree des messages pour chaque commande
        # on calcule la direction en fonction de l'axe de direction
        # on calcule le gaz et le frein en fonction de l'axe de gaz/frein
        # on gere la securite (deadman) : si le bouton deadman n'est pas appuye, on force l'arret
        # enfin on publie les commandes sur les topics appropries
        # creation des messages de commande
        cmd_steer = Float64()
        cmd_throt = Float64()
        cmd_brake = Float64()
        cmd_gear = UInt8()

        # calcul de la direction : angle de direction proportionnel a l'axe de la manette multiplie par l'angle max
        cmd_steer.data = msg.axes[self.idx_steer] * self.max_steer
        
        # boite de vitesse : on envoie l'etat actuel de la boite de vitesse
        cmd_gear.data = int(self.current_gear)

        #  ici on verifie l'etat du bouton deadman si il est actionne ou pas
        if msg.buttons[self.idx_deadman] == 0:
            # si bouton relache : on force l'arret gaz = 0 , frein = max
            cmd_throt.data = 0.0
            cmd_brake.data = self.max_brake
        else:
            # si bouton appuye : on calcule gaz/frein normalement 
                # raw_val : valeur brute de l'axe de gaz/frein axes vertical entre -1 et 1
            raw_val = msg.axes[self.idx_throt]
            
            
            # si raw_val > 0 on est en mode gaz sinon en mode frein 
            # on calcule la commande de gaz en multipliant la valeur brute par la valeur max de gaz
            # on calcule la commande de frein en multipliant la valeur absolue de la valeur brute par la valeur max de frein
            if raw_val > 0.0:
                cmd_throt.data = raw_val * self.max_throttle
                cmd_brake.data = 0.0
            else:
                cmd_throt.data = 0.0
                cmd_brake.data = abs(raw_val) * self.max_brake

        # publication des commandes
        self.pub_steer.publish(cmd_steer)
        self.pub_throt.publish(cmd_throt)
        self.pub_brake.publish(cmd_brake)

        self.pub_gear.publish(cmd_gear)

        # --- publish telemetry ---
        rx, ry, ryaw = self.get_robot_pose()
        telemetry_data = [
            float(cmd_steer.data),      # Steer
            float(cmd_throt.data),      # Throttle
            float(cmd_brake.data),      # Brake
            float(self.current_speed),  # Speed
            float(3.5 - self.current_dist), # CTE (Relative to 3.5m lane center)
            float(rx),                  # X
            float(ry),                  # Y
            float(ryaw)                 # Yaw
        ]
        msg_tel = Float64MultiArray()
        msg_tel.data = telemetry_data
        self.pub_telemetry.publish(msg_tel)

def main(args=None):
    rclpy.init(args=args)
    node = TeleopNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()