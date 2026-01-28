# ! coding: utf8

"""
Ce noeud agit comme un arbitre entre deux sources de commandes : la teleoperation (prioritaire)
et l'autopilot (secondaire).
Il assure que si l'humain touche au joystick, l'autopilot est coupe temporairement.

Abonnements (Inputs):
    - /teleop/steering_cmd (std_msgs/Float64): Commande volant prioritaire
    - /teleop/throttle_cmd (std_msgs/Float64): Commande gaz prioritaire
    - /autopilot/steering_cmd (std_msgs/Float64): Commande volant secondaire
    - /autopilot/throttle_cmd (std_msgs/Float64): Commande gaz secondaire

Publications (Outputs):
    - /audibot/steering_cmd (std_msgs/Float64): Commande finale envoyee a la voiture
    - /audibot/throttle_cmd (std_msgs/Float64): Commande finale envoyee a la voiture

Parametres:
    - timeout (float): Temps en secondes apres la derniere commande teleop avant de redonner la main a l'autopilot.
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64

class CommandMux(Node):
    """
    Classe principale du multiplexeur.
    Elle stocke le temps de la derniere commande prioritaire recue.
    """

    def __init__(self):
        super().__init__('command_mux')

        # Parametre de timeout : combien de temps (en secondes) l'autopilot reste bloque
        # apres que l'humain ait lache le joystick. Defaut a 0.5 seconde.
        self.declare_parameter('timeout', 0.5)
        
        # Etat interne
        # Au debut, on met 0 (ou tres vieux) pour dire "pas de commande reelle recue"
        # IMPORTANT : On doit utiliser le meme type de clock que le noeud (ROS_TIME si simu)
        self.last_teleop_time = rclpy.time.Time(seconds=0, clock_type=self.get_clock().clock_type)

        # PUBLISHERS
        # C est ici qu on parle a la voiture
        self.pub_steering = self.create_publisher(Float64, '/audibot/steering_cmd', 10)
        self.pub_throttle = self.create_publisher(Float64, '/audibot/throttle_cmd', 10)

        # SUBSCRIPTIONS
        
        # 1. Source Prioritaire (Teleop)
        # Quand on recoit une commande ici, on la transmet TOUT DE SUITE et on note l'heure
        self.create_subscription(Float64, '/teleop/steering_cmd', self.teleop_steering_cb, 10)
        self.create_subscription(Float64, '/teleop/throttle_cmd', self.teleop_throttle_cb, 10)

        # 2. Source Secondaire (Autopilot)
        # Quand on recoit une commande ici, on verifie d'abord si le teleop dort depuis assez longtemps
        self.create_subscription(Float64, '/autopilot/steering_cmd', self.autopilot_steering_cb, 10)
        self.create_subscription(Float64, '/autopilot/throttle_cmd', self.autopilot_throttle_cb, 10)

        self.get_logger().info("CommandMux demarre. Priorite au Teleop.")
        


    # CALLBACKS TELEOP (PRIORITAIRE)

    def teleop_steering_cb(self, msg):
        """
        Recoit la commande volant du joystick.
        Action : Met a jour le timer d'activite et transmet immediatement.
        """
        self.update_teleop_timer()
        self.pub_steering.publish(msg)

    def teleop_throttle_cb(self, msg):
        """
        Recoit la commande gaz du joystick.
        Action : Met a jour le timer d'activite et transmet immediatement.
        """
        self.update_teleop_timer()
        self.pub_throttle.publish(msg)

    def update_teleop_timer(self):
        """Met a jour le timestamp de derniere activite humaine."""
        self.last_teleop_time = self.get_clock().now()


    # CALLBACKS AUTOPILOT (SECONDAIRE)

    def autopilot_steering_cb(self, msg):
        """
        Recoit la commande volant de l'IA.
        Action : Ne transmet QUE si le delai est ecoule.
        """
        if self.is_teleop_idle():
            self.pub_steering.publish(msg)
        # else: on ignore silencieusement ou on peut logger en debug
        # self.get_logger().debug("Autopilot steering blocked by teleop override")

    def autopilot_throttle_cb(self, msg):
        """
        Recoit la commande gaz de l'IA.
        Action : Ne transmet QUE si le delai est ecoule.
        """
        if self.is_teleop_idle():
            self.pub_throttle.publish(msg)


    # LOGIQUE DE PRIORITE

    def is_teleop_idle(self):
        """
        Verifie si le teleop est inactif depuis plus longtemps que le timeout.
        Retourne True si on peut laisser passer l'autopilot.
        """
        timeout_sec = self.get_parameter('timeout').value
        
        # Calcul du temps ecoule depuis la derniere commande teleop
        now = self.get_clock().now()
        elapsed = now - self.last_teleop_time
        
        # On convertit la duree en secondes (float)
        elapsed_sec = elapsed.nanoseconds / 1e9
        
        # Si ca fait plus longtemps que le timeout, c'est bon
        # On ajoute une securite pour le cas ou le temps saute en arriere (reset simu)
        if elapsed_sec < 0:
            self.last_teleop_time = rclpy.time.Time(seconds=0, clock_type=self.get_clock().clock_type)
            return True

        return elapsed_sec > timeout_sec


def main(args=None):
    rclpy.init(args=args)
    node = CommandMux()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()

if __name__ == '__main__':
    main()
