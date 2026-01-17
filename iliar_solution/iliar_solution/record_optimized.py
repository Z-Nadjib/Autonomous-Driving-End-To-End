"""
RECORDER FINAL - BINAIRE OPTIMISE + TELEMETRIE COMPLETE
Contient : Images (JPEG) + Volant + Gaz + Frein + Vitesse + CTE + dCTE
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float64MultiArray
import numpy as np
import os
import struct
from datetime import datetime

class DatasetRecorder(Node):
    def __init__(self):
        super().__init__("dataset_recorder")

        self.get_logger().info("Recorder (Full Telemetry) started !")

        # configuration chemin et fichier 
        self.declare_parameter('circuit_name', 'circuit_inconnu')
        circuit_raw = self.get_parameter('circuit_name').value
        self.circuit_name = circuit_raw.replace('.sdf', '')
        self.declare_parameter('control_mode', 'unknown')
        self.mode = self.get_parameter('control_mode').value
        self.date_str = datetime.now().strftime("%d-%m-%Y")

        default_path = os.path.join(os.path.expanduser('~'), 'iliardataset_rec_bin')
        self.declare_parameter('dataset_path', default_path)
        self.output_path = self.get_parameter('dataset_path').value

        if not os.path.exists(self.output_path):
            os.makedirs(self.output_path, exist_ok=True)

        # variables de donnees 
        self.chunk_size = 500
        self.chunk_idx = 0
        self.buffer = []

        # variables pour le calcul de la derivee
        self.prev_cte = 0.0
        self.is_first_msg = True

        # stockage de la derniere telemetrie complete
        # structure : {steer, thr, brake, speed, cte, d_cte}
        self.last_telemetry = None 

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # abonnements 
        
        # on remplace l'abonnement /steering par /mpc/telemetry
        # cela nous donne acces a toutes les infos du dashboard
        self.telemetry_sub = self.create_subscription(
            Float64MultiArray,
            '/mpc/telemetry',
            self.on_telemetry,
            qos_profile,
        )

        self.sub_l = Subscriber(self, CompressedImage, '/left_image', qos_profile=qos_profile)
        self.sub_c = Subscriber(self, CompressedImage, '/front_image', qos_profile=qos_profile)
        self.sub_r = Subscriber(self, CompressedImage, '/right_image', qos_profile=qos_profile)

        self.ts = ApproximateTimeSynchronizer([self.sub_l, self.sub_c, self.sub_r], queue_size=10, slop=0.1)
        self.ts.registerCallback(self.record_cb)

    def on_telemetry(self, msg: Float64MultiArray):
        """
        Recoit le vecteur complet du MPC.
        msg.data = [steer, thr, brake, v, cte, rx, ry, ryaw, ...]
        """
        data = msg.data
        if len(data) < 5: return

        current_cte = data[4]
        
        # calcul de la derivee (dcte)
        # dcte > 0 : la voiture s'eloigne de la ligne vers l'exterieur
        # dcte < 0 : la voiture revient vers la ligne (convergence)
        if self.is_first_msg:
            d_cte = 0.0
            self.is_first_msg = False
        else:
            # simple difference finie. comme le mpc tourne a frequence fixe (20hz),
            # la difference suffit pour representer la derivee.
            d_cte = current_cte - self.prev_cte

        self.prev_cte = current_cte

        # on stocke tout ce qui est interessant
        self.last_telemetry = {
            'steer': data[0],
            'thr':   data[1],
            'brake': data[2],
            'speed': data[3],
            'cte':   current_cte,
            'd_cte': d_cte
        }

    def record_cb(self, left_msg, front_msg, right_msg):
        """Synchronisation Images + Telemetrie"""
        
        if self.last_telemetry is None:
            return
        
        # recuperation des images brutes (jpeg bytes)
        l_bytes = bytes(left_msg.data)
        c_bytes = bytes(front_msg.data)
        r_bytes = bytes(right_msg.data)

        # on ajoute le paquet complet au buffer
        self.buffer.append({
            'meta': self.last_telemetry, # contient steer, cte, dcte etc.
            'left': l_bytes,
            'front': c_bytes,
            'right': r_bytes
        })
        
        if len(self.buffer) >= self.chunk_size:
            self.save_binary_chunk()

    def save_binary_chunk(self):
        filename = f"{self.circuit_name}_{self.mode}_{self.date_str}_chunk_{self.chunk_idx}.bin"
        full_path = os.path.join(self.output_path, filename)
        
        self.get_logger().info(f"Ecriture Binaire Etendue : {full_path}...")

        try:
            with open(full_path, 'wb') as f:
                num_frames = len(self.buffer)
                
                # nombre de frames (q)
                f.write(struct.pack('Q', num_frames))

                # reservation index table (n * 8 bytes)
                f.write(b'\x00' * (num_frames * 8))
                offsets = []

                # payload
                for sample in self.buffer:
                    offsets.append(f.tell())

                    meta = sample['meta']
                    
                    # nouveau format d'en-tete par sample :
                    # on stocke 6 valeurs flottantes (double) + 3 tailles (ulonglong)
                    # 'ddddddqqq' signifie :
                    # d=steer, d=thr, d=brake, d=speed, d=cte, d=dcte
                    # q=sizel, q=sizec, q=sizer
                    
                    header_sample = struct.pack(
                        'ddddddQQQ', 
                        meta['steer'], meta['thr'], meta['brake'], 
                        meta['speed'], meta['cte'], meta['d_cte'],
                        len(sample['left']), len(sample['front']), len(sample['right'])
                    )
                    
                    f.write(header_sample)
                    f.write(sample['left'])
                    f.write(sample['front'])
                    f.write(sample['right'])

                # remplissage index
                f.seek(8)
                for off in offsets:
                    f.write(struct.pack('Q', off))

            self.get_logger().info(f"Chunk {self.chunk_idx} sauvegarde avec succes.")

        except Exception as e:
            self.get_logger().error(f"Erreur ecriture : {e}")

        self.chunk_idx += 1
        self.buffer = []

def main(args=None):
    rclpy.init(args=args)
    dataset_recorder = DatasetRecorder()
    try: rclpy.spin(dataset_recorder)
    except KeyboardInterrupt: pass
    rclpy.try_shutdown()

if __name__ == "__main__":
    main()