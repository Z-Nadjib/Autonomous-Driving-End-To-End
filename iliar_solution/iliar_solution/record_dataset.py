#! coding: utf-8

"""
Listen to the images and steering command and save them to disk.

Subscriptions:
        - `/left_image` (sensor_msgs/CompressedImage)
        - `/front_image` (sensor_msgs/CompressedImage)
        - `/right_image` (sensor_msgs/CompressedImage)
        - `/steering` (std_msgs/Float64)

Publications:

Parameters:

"""

# External imports
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from cv_bridge import CvBridge , CvBridgeError
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float64
import numpy as np
import os

class DatasetRecorder(Node):
    """Listen to the images and steering command and save them to disk.
    This node is used to record the dataset for training the neural network.
    """

    def __init__(self):
        super().__init__("dataset_recorder")

        self.get_logger().info("Recorder started !")

        # ============================== CONFIGURATION DU CHEMIN  ==============================
        '''
        On configure le chemin de sauvegarde du dataset. Par défaut, on le met dans ~/Dataset/iliardataset
        mais l'utilisateur peut le changer en passant le paramètre dataset_path lors du lancement du noeud.
        exemple : ros2 launch iliar_solution iliar_record.launch.xml dataset_path:=/home/nadjib/Dataset/Test1
        '''

        default_path = os.path.join(os.path.expanduser('~'), 'Dataset', 'iliardataset')

        # On déclare le paramètre Si on ne donne rien dans le terminal il prend default_path
        self.declare_parameter('dataset_path', default_path)
        self.output_path = self.get_parameter('dataset_path').value

        # Création du dossier s'il n'existe pas
        if not os.path.exists(self.output_path):
            try:
                os.makedirs(self.output_path)
                self.get_logger().info(f"Dossier créé : {self.output_path}")
            except OSError as e:
                self.get_logger().error(f"Impossible de créer le dossier : {e}")
        else:
            self.get_logger().info(f"Sauvegarde dans : {self.output_path}")
            

        # ============================== PARAMETRES INITIALISATION  ==============================
        '''
            on initialise les paramètres du noeud
            chunk_size : nombre d'images avant sauvegarde
            chunk_idx : index du chunk courant
            bridge : CvBridge pour convertir les images ROS en OpenCV
            frames : liste pour stocker les images
            steerings : liste pour stocker les valeurs de steering
        '''

        # Taille des chunks avant sauvegarde (nombre d'images par fichier) 
        self.chunk_size = 500
        self.chunk_idx = 0

        # CvBridge pour convertir les images ROS en images OpenCV
        self.bridge = CvBridge()

        # Conteneurs pour stocker temporairement les données avant la sauvegarde sur le disque
        self.frames = []
        self.steerings = []

        # Dernière valeur de steering reçue
        self.last_steering = None

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ============================== ABONNEMENTS  ==============================
        '''
            On initialise les abonnements aux topics.
            On utilise un profil QoS personnalisé pour les images et le steering.
            pour les images on utilise BEST_EFFORT car on peut se permettre de perdre des images
            pour le steering on utilise aussi BEST_EFFORT car c'est une commande en continue
        '''

        # abonnements pour le topic de volant 
        self.steering_sub = self.create_subscription(
            Float64,
            '/steering',
            self.on_steering,
            qos_profile,
        )

        # abonnements pour les images
        '''  
        Remarque : on utilise pas les abonnements classiques de ROS2 comme le steering_sub 
        car on veut synchroniser les images. On utilise donc message_filters pour cela.
        comme ca avec subsciber de message_filters on envoi pas les messages directement au callback 
        mais on les synchronise avant avec ApproximateTimeSynchronizer
        '''
        self.sub_l = Subscriber(self, CompressedImage, '/left_image', qos_profile=qos_profile)
        self.sub_c = Subscriber(self, CompressedImage, '/front_image', qos_profile=qos_profile)
        self.sub_r = Subscriber(self, CompressedImage, '/right_image', qos_profile=qos_profile)


        # ============================== SYNCHRONISATION  ==============================
        '''
        on utilise ApproximateTimeSynchronizer pour synchroniser les images
        on lui passe la liste des subscribers,
        la taille de la queue (10),
        et le slop (0.1) qui est la tolérance de temps entre les messages
        enfin on enregistre le callback record_cb qui sera appelé lorsque les messages sont synchronisés
        '''
        self.ts = ApproximateTimeSynchronizer([self.sub_l, self.sub_c, self.sub_r], queue_size=10, slop=0.1)
        self.ts.registerCallback(self.record_cb)

    def on_steering(self, msg: Float64):
        """Callback for the steering topic."""
        # enregistrer la derniere valeur de steering
        self.last_steering = msg.data

    def record_cb(
        self,
        left_msg: CompressedImage,
        front_msg: CompressedImage,
        right_msg: CompressedImage,
    ):
        """
        Listen to the synchronized images and collect
        both the images and steering command. When the
        chunk size is reached, dump the data on the disk.
        """

        # Si on a pas encore de valeur de steering on fait rien
        if self.last_steering is None:
            return
        
        # Conversion des images ROS en OpenCV et stockage dans les listes
        try:
            cv_left = self.bridge.compressed_imgmsg_to_cv2(left_msg, "bgr8")
            cv_front = self.bridge.compressed_imgmsg_to_cv2(front_msg, "bgr8")
            cv_right = self.bridge.compressed_imgmsg_to_cv2(right_msg, "bgr8")

            self.frames.append([cv_left, cv_front, cv_right])
            self.steerings.append(self.last_steering)

        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge Debugger: {e}")
            return
        
        # Vérification si on a atteint la taille du chunk pour sauvegarder
        if len(self.frames) == self.chunk_size:
                    
                    filename = f"dataset_chunk_{self.chunk_idx}.npz"
                    full_path = os.path.join(self.output_path, filename)
                    
                    self.get_logger().info(f"Sauvegarde de {full_path}...")
                    
                    np_frames = np.array(self.frames) 
                    np_steerings = np.array(self.steerings)
                    # Sauvegarde des données dans un fichier compressé
                    np.savez_compressed(full_path, images=np_frames, commands=np_steerings)
                    
                    self.chunk_idx += 1
                    self.frames = []
                    self.steerings = []

def main(args=None):
    """Instantiation node and class."""
    rclpy.init(args=args)

    # Create node
    dataset_recorder = DatasetRecorder()

    # Run
    try:
        rclpy.spin(dataset_recorder)
    except KeyboardInterrupt:
        pass

    # end
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
