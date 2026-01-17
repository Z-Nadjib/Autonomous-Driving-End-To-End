"""
Noeud Autopilot pour la conduite autonome :
- Charge un modele ONNX
- S'abonne aux images camera
- Realise l'inference (prediction)
- Publie les commandes de direction et d'acceleration
"""

import os
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float64
from sensor_msgs.msg import CompressedImage
import message_filters
import onnxruntime as ort
import numpy as np
import cv2
import cv_bridge

class Autopilot(Node):
    def __init__(self):
        super().__init__('autopilot')
        
        # declaration des parametres
        self.declare_parameter('model_path', '')
        self.declare_parameter('max_throttle', 0.1)

        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.throttle_val = self.get_parameter('max_throttle').get_parameter_value().double_value
        
        # verification du modele
        if not model_path or not os.path.exists(model_path):
            self.get_logger().error(f"ERREUR: Modele introuvable a : {model_path}")
            raise FileNotFoundError(f"Modele introuvable: {model_path}")

        try:
            # chargement de la session onnx
            self.ort_session = ort.InferenceSession(model_path)
            self.get_logger().info(f"Modele charge : {model_path}")
            
            input_names = [i.name for i in self.ort_session.get_inputs()]
            self.get_logger().info(f"Le modele attend les entrees : {input_names}")
            
        except Exception as e:
            self.get_logger().error(f"Erreur ONNX : {e}")
            raise e
        
        # publishers pour le controle du vehicule
        self.steer_pub = self.create_publisher(Float64, 'steering_cmd', 10)
        self.throttle_pub = self.create_publisher(Float64, 'throttle_cmd', 10)
        
        # abonnement aux cameras avec synchronisation temporelle
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)

        self.sub_left = message_filters.Subscriber(self, CompressedImage, 'left_image', qos_profile=qos)
        self.sub_front = message_filters.Subscriber(self, CompressedImage, 'front_image', qos_profile=qos)
        self.sub_right = message_filters.Subscriber(self, CompressedImage, 'right_image', qos_profile=qos)

        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.sub_left, self.sub_front, self.sub_right],
            queue_size=10,
            slop=0.1
        )
        self.ts.registerCallback(self.control_callback)
        
        self.br = cv_bridge.CvBridge()
        self.get_logger().info("Autopilot demarre et pret.")

    def process_one_image(self, msg):
            """
            Traite une seule image : Decodage -> Redimensionnement -> Normalisation -> Transposition (CHW) -> Dimension Batch
            """
            
            np_arr = np.frombuffer(msg.data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            img = cv2.resize(img, (128, 128)) 

            img = img.astype(np.float32) / 255.0
            
            # conversion hwc vers chw
            img = np.transpose(img, (2, 0, 1))

            # ajout de la dimension batch
            img = np.expand_dims(img, axis=0)
            
            return img

    def control_callback(self, left_msg, front_msg, right_msg):
        """
        Appele quand les 3 images sont disponibles et synchronisees
        """
        try:
            # pre-traitement des images
            tensor_l = self.process_one_image(left_msg)
            tensor_c = self.process_one_image(front_msg)
            tensor_r = self.process_one_image(right_msg)

            # preparation des entrees pour onnx
            inputs = {
                'left': tensor_l,
                'forward': tensor_c,  
                'right': tensor_r
            }

            # inference
            outputs = self.ort_session.run(None, inputs)
            
            steering_prediction = float(outputs[0][0])
            
            # publication des commandes
            msg_steer = Float64()
            msg_steer.data = steering_prediction
            self.steer_pub.publish(msg_steer)

            msg_thr = Float64()
            msg_thr.data = self.throttle_val
            self.throttle_pub.publish(msg_thr)

        except Exception as e:
            self.get_logger().warn(f"Erreur lors de l'inference : {e}")

def main(args=None):
    rclpy.init(args=args)
    node = Autopilot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()