''' Teleop Node pour la téléopération d'un véhicule via une manette.
    Ce noeud ROS2 reçoit les entrées d'une manette (via le topic /joy) et publie les commandes 
    de direction, de gaz, de frein et de boîte de vitesse.
    Les paramètres permettent de configurer les valeurs max de direction, 
    de gaz et de frein, ainsi que les indices des axes et boutons de la manette.
    La méthode joy_cb traite les messages reçus de la manette, calcule les commandes 
    en fonction des entrées et publie les commandes.
'''


import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import Float64, UInt8
from enum import IntEnum


#  Class pour les modes de boîte de vitesse 
#  0 pour la première vitesse heureusment c'est une automatique , 1 pour la marche arrière

class Gear(IntEnum):
    DRIVE = 0
    REVERSE = 1

# La classe principale du noeud de téléopération 

class TeleopNode(Node):

    ''' Noeud ROS2 pour la téléopération d'un véhicule via une manette. '''
    ''' Dans cette class on initialise les paramètres, les abonnements et les publications. '''
    ''' Les Paramètres permettent de configurer les valeurs max de direction, de gaz et de frein, ainsi que les indices des axes et boutons de la manette. '''
    ''' la partie pub/sub permet de recevoir les messages de la manette et de publier les commandes de direction, de gaz, de frein et de boîte de vitesse. '''
    ''' La méthode joy_cb traite les messages reçus de la manette, calcule les commandes en fonction des entrées et publie les commandes. '''

    def __init__(self):
        # On fait hériter de la classe Node et on initialise le noeud avec le nom 'teleop_command'
        super().__init__('teleop_command')

        ''' Dans cette partie on declare les parametres'''
        ''' C'est plus pratique de passer les parametres comme arguments 
            que lancer un colcon build a chaque fois qu'on veut changer 
            une valeur (témoignage personnel) '''
        
        '''  max_steer : angle max de direction '''
        '''  max_throttle : valeur max de gaz '''
        '''  max_brake : valeur max de frein '''

        self.declare_parameter('max_steer', 12.0)
        self.declare_parameter('max_throttle', 1.0)
        self.declare_parameter('max_brake', 8000.0)

        ''' axis_steering : index de l'axe de direction sur la manette (horizontal) '''
        ''' axis_throttle : index de l'axe de gaz/frein sur la manette (vertical)'''
        ''' button_deadman : index du bouton de sécurité (deadman) ici on a choisi 0 = A (xbox manette) '''
        ''' button_gear_drive : index du bouton pour passer en mode DRIVE (3 = Y) '''
        ''' button_gear_reverse : index du bouton pour passer en mode REVERSE (1 = B) '''

        self.declare_parameter('axis_steering', 0)
        self.declare_parameter('axis_throttle', 1)
        self.declare_parameter('button_deadman', 0)
        self.declare_parameter('button_gear_drive', 3)
        self.declare_parameter('button_gear_reverse', 1)

        ''' On récupère les valeurs des paramètres si c'est défini par l'utilisateur sinon par défaut '''

        self.max_steer = self.get_parameter('max_steer').value # parametre par defaut 12
        self.max_throttle = self.get_parameter('max_throttle').value # parametre par defaut 1
        self.max_brake = self.get_parameter('max_brake').value # parametre par defaut 8000

        self.idx_steer = self.get_parameter('axis_steering').value # parametre par defaut 0 , horizontal
        self.idx_throt = self.get_parameter('axis_throttle').value # parametre par defaut 1 , vertical
        self.idx_deadman = self.get_parameter('button_deadman').value # le boutton A 
        self.idx_drive = self.get_parameter('button_gear_drive').value # le boutton Y
        self.idx_reverse = self.get_parameter('button_gear_reverse').value # le boutton B

        ''' Dans cette partie on initialise les abonnements et les publications '''
        ''' On s'abonne au topic /joy pour recevoir les messages de type Joy (manette) '''
        ''' On publie les commandes de direction, de gaz, de frein et de boîte de vitesse '''
        ''' create_subscription/publisher(msg_type, topic_name, callback, qos)
            msg_type : type de message 
            topic_name : nom du topic
            callback : fonction de rappel pour traiter les messages reçus
            qos : qualité de service taille de la file d'attente '''
        
        self.joy_sub = self.create_subscription(Joy, '/joy', self.joy_cb, 10) 
        self.pub_steer = self.create_publisher(Float64, 'steering_cmd', 10)
        self.pub_throt = self.create_publisher(Float64, 'throttle_cmd', 10)
        self.pub_brake = self.create_publisher(Float64, 'brake_cmd', 10)
        self.pub_gear = self.create_publisher(UInt8, 'gear_cmd', 10)

        # État interne de la boîte de vitesse
        self.current_gear = Gear.DRIVE

        # Notre noeud est prêt on peut briser des arbres maintenant c'est aussi un témoignage aussi
        self.get_logger().info("TeleopNode prêt.")

    # la fonction joy callback
    def joy_cb(self, msg: Joy):

        '''
            dans cette fonction on traite les messages reçus de la manette
            dans la ligne créate subscription on a défini que les messages reçus sont de type Joy 
            et on les reçoit en paramètre msg et ils seront traités par cette fonction
            son role est de calculer les commandes en fonction des entrées de la manette
            et de publier les commandes sur les topics appropriés
        '''

        # Sécurité basique : Vérification de la taille des tableaux axes et buttons
        if len(msg.axes) <= self.idx_throt or len(msg.buttons) <= self.idx_deadman:
            return

        '''
            Dans  cette partie on fait de la gestion de la boîte de vitesse
            si le bouton de DRIVE est appuyé on passe en mode DRIVE
            si le bouton de REVERSE est appuyé on passe en mode REVERSE
            if boutton y = appuyé : on est en mode DRIVE
            elif boutton B = appuyé : on est en mode REVERSE
        '''

        if msg.buttons[self.idx_drive] == 1:
            self.current_gear = Gear.DRIVE
            self.get_logger().info("Mode: DRIVE")
        elif msg.buttons[self.idx_reverse] == 1:
            self.current_gear = Gear.REVERSE
            self.get_logger().info("Mode: REVERSE")

        '''
            Dans cette partie on calcule les commandes de direction, de gaz, de frein et de boîte de vitesse
            on crée des messages pour chaque commande
            on calcule la direction en fonction de l'axe de direction
            on calcule le gaz et le frein en fonction de l'axe de gaz/frein
            on gère la sécurité (deadman) : si le bouton deadman n'est pas appuyé, on force l'arrêt
            enfin on publie les commandes sur les topics appropriés
        '''
        # Création des messages de commande
        cmd_steer = Float64()
        cmd_throt = Float64()
        cmd_brake = Float64()
        cmd_gear = UInt8()

        # Calcul de la direction : angle de direction proportionnel à l'axe de la manette multiplié par l'angle max
        cmd_steer.data = msg.axes[self.idx_steer] * self.max_steer
        
        # Boîte de vitesse : on envoie l'état actuel de la boîte de vitesse
        cmd_gear.data = int(self.current_gear)

        #  Ici on verifie l'état du bouton deadman si il est actionné ou pas
        if msg.buttons[self.idx_deadman] == 0:
            # Si bouton relâché : On force l'arrêt Gaz = 0 , Frein = max
            cmd_throt.data = 0.0
            cmd_brake.data = self.max_brake
        else:
            # Si bouton appuyé : On calcule Gaz/Frein normalement 
            '''
                raw_val : valeur brute de l'axe de gaz/frein axes vertical entre -1 et 1
            '''
            raw_val = msg.axes[self.idx_throt]
            
            
            ''' Si raw_val > 0 on est en mode gaz sinon en mode frein 
            on calcule la commande de gaz en multipliant la valeur brute par la valeur max de gaz
            on calcule la commande de frein en multipliant la valeur absolue de la valeur brute par la valeur max de frein
            '''
            if raw_val > 0.0:
                cmd_throt.data = raw_val * self.max_throttle
                cmd_brake.data = 0.0
            else:
                cmd_throt.data = 0.0
                cmd_brake.data = abs(raw_val) * self.max_brake

        # ''' Publication des commandes '''
        self.pub_steer.publish(cmd_steer)
        self.pub_throt.publish(cmd_throt)
        self.pub_brake.publish(cmd_brake)
        self.pub_gear.publish(cmd_gear)

def main(args=None):
    rclpy.init(args=args)
    node = TeleopNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()