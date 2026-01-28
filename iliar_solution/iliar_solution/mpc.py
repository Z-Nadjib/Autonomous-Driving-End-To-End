
"""
CONTROLEUR MPC FINAL - ILIAR SOLUTION
Version : PRET POUR EVALUATION
- Optimise pour le jeu de donnees Steering Only
- Latence : 0.45s (Anticipation forte)
- Poids : Penalise le freinage pour forcer le braquage pur a vitesse constante
"""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R

class MPCFinal(Node):
    def __init__(self):
        super().__init__("mpc_final")

        # parametres de configuration
        self.declare_parameter("horizon", 30)       
        self.declare_parameter("dt", 0.10)          
        self.declare_parameter("wheelbase", 2.7)    
        self.declare_parameter("lateral_offset", 3.5) 
        self.declare_parameter("steer_sign", 1.0) 
        self.declare_parameter("debug_predictions", False)

        # limites physiques du vehicule
        self.declare_parameter("ref_speed", 0.0)      
        self.declare_parameter("max_steer", 0.0)      
        self.declare_parameter("max_throttle", 0.0)   
        self.declare_parameter("max_brake", 0.0)   

        # poids de la fonction de cout
        # reglage specifique pour le braquage seul
        
        self.w_cte = 2000.0    # priorite absolue rester sur la ligne
        self.w_epsi = 2000.0   # priorite absolue garder le bon cap
        self.w_vel = 2000.0    # maintien de la vitesse suffisant
        self.w_delta = 10000.0   # tres bas on autorise les grands angles de braquage
        self.w_ddelta = 100000.0  # tres bas on autorise les mouvements brusques du volant
        
        self.w_acc = 2000.0     
        self.w_dacc = 2000.0  

        # variables internes
        self.path = None            
        self.current_speed = 0.0    
        self.last_steer = 0.0       
        self.last_acc = 0.0 
        self.prev_sol = None
        
        # initialisation ros
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        self.sub_path = self.create_subscription(Path, "/road_path", self.path_cb, 10)
        self.sub_odom = self.create_subscription(Odometry, "/audibot/odom", self.odom_cb, 10)
        
        self.pub_steer = self.create_publisher(Float64, "/audibot/steering_cmd", 10)
        self.pub_throttle = self.create_publisher(Float64, "/audibot/throttle_cmd", 10)
        self.pub_brake = self.create_publisher(Float64, "/audibot/brake_cmd", 10)
        
        self.pub_poly = self.create_publisher(Path, "/mpc/debug_poly", 10)     
        self.pub_pred = self.create_publisher(Path, "/mpc/debug_pred", 10)     
        self.pub_pts  = self.create_publisher(Marker, "/mpc/debug_points", 10) 
        self.pub_telemetry = self.create_publisher(Float64MultiArray, "/telemetry", 10)

        self.timer = self.create_timer(0.05, self.control_loop)
        self.get_logger().info("MPC FINAL (MODE EVALUATION) PRET.")

    def path_cb(self, msg):
        self.path = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])

    def odom_cb(self, msg):
        self.current_speed = msg.twist.twist.linear.x

    def get_robot_pose(self):
        try:
            trans = self.tf_buffer.lookup_transform("world", "prius", rclpy.time.Time())
            x = trans.transform.translation.x
            y = trans.transform.translation.y
            q = trans.transform.rotation
            rot = R.from_quat([q.x, q.y, q.z, q.w])
            yaw = rot.as_euler('xyz')[2]
            return x, y, yaw
        except: return None, None, None

    def global_to_vehicle(self, rx, ry, ryaw, points):
        dx = points[:, 0] - rx; dy = points[:, 1] - ry
        c, s = np.cos(-ryaw), np.sin(-ryaw)
        return np.column_stack((dx * c - dy * s, dx * s + dy * c))

    def control_loop(self):
        if self.path is None: return
        rx, ry, ryaw = self.get_robot_pose()
        if rx is None: return

        # vision decalee
        # on cherche le point le plus proche sur le chemin
        dists = np.sum((self.path - np.array([rx, ry]))**2, axis=1)
        min_idx = np.argmin(dists)
        
        # on regarde 5 points devant pour eviter les bugs d interpolation sous la voiture
        shift = 5 
        idxs = [(min_idx + shift + i*2) % len(self.path) for i in range(15)]
        
        pts_global = self.path[idxs]
        pts_local = self.global_to_vehicle(rx, ry, ryaw, pts_global)
        
        offset = self.get_parameter("lateral_offset").value
        pts_local[:, 1] -= offset 
        self.publish_debug_points(pts_local)

        try: coeffs = np.polyfit(pts_local[:, 0], pts_local[:, 1], 3)
        except: return

        cte = coeffs[3]               
        epsi = -math.atan(coeffs[2])  
        
        # securite sortie de route
        if abs(cte) > 6.0:
            self.get_logger().error(f"SORTIE DE ROUTE (CTE={cte:.1f}m). FREINAGE URGENCE.")
            self.pub_throttle.publish(Float64(data=0.0))
            self.pub_brake.publish(Float64(data=5000.0))
            return

        # recuperation des parametres physiques
        dt = self.get_parameter("dt").value
        L = self.get_parameter("wheelbase").value
        LIMIT_STEER = self.get_parameter("max_steer").value
        LIMIT_THROTTLE = self.get_parameter("max_throttle").value
        LIMIT_BRAKE = self.get_parameter("max_brake").value
        
        v = max(self.current_speed, 0.1) 

        # compensation de latence
        # on projette l etat du vehicule dans le futur
        # cela permet de braquer avant le virage et non dedans
        latency = 0.45  
        
        pred_px = v * latency
        pred_py = 0.0
        pred_psi = - (v/L) * self.last_steer * latency
        pred_v = v + self.last_acc * latency
        pred_cte = cte + v * math.sin(epsi) * latency
        pred_epsi = epsi - (v/L) * self.last_steer * latency

        state_vector = [pred_px, pred_py, pred_psi, pred_v, pred_cte, pred_epsi]

        # resolution mpc
        steer, acc, mpc_x, mpc_y = self.solve_mpc(state_vector, coeffs)

        # application des commandes
        sign = self.get_parameter("steer_sign").value
        final_steer = steer * sign
        final_thr = 0.0; final_brake = 0.0
        
        if acc > 0:
            final_thr = min(acc, LIMIT_THROTTLE)
            if self.current_speed < 0.1: final_thr = 0.5 # kickstart pour demarrer
        else:
            final_brake = -acc * 2500.0 
        
        # limitation des valeurs
        final_steer = max(min(final_steer, LIMIT_STEER), -LIMIT_STEER)
        final_thr = max(min(final_thr, 1.0), 0.0)
        final_brake = max(min(final_brake, LIMIT_BRAKE), 0.0)

        self.last_steer = steer
        self.last_acc = acc

        # publication sur les topics
        self.pub_steer.publish(Float64(data=float(final_steer)))
        self.pub_throttle.publish(Float64(data=float(final_thr)))
        self.pub_brake.publish(Float64(data=float(final_brake)))

        # envoi de la telemetrie pour le dashboard
        telemetry_data = [
            float(final_steer), float(final_thr), float(final_brake), 
            float(self.current_speed), float(cte),
            float(rx), float(ry), float(ryaw)
        ]
        # ajout des predictions si disponibles
        for px, py in zip(mpc_x, mpc_y):
            telemetry_data.append(px); telemetry_data.append(py)

        msg_telemetry = Float64MultiArray()
        msg_telemetry.data = telemetry_data
        self.pub_telemetry.publish(msg_telemetry)

        # visualisation debug
        self.publish_poly(coeffs)
        # on publie la trajectoire predite dans rviz si l option est activee
        if self.get_parameter("debug_predictions").value:
            self.publish_pred(mpc_x, mpc_y)

    def solve_mpc(self, state, coeffs):
        N = self.get_parameter("horizon").value
        dt = self.get_parameter("dt").value
        ref_v = self.get_parameter("ref_speed").value 
        L = self.get_parameter("wheelbase").value
        limit_steer = self.get_parameter("max_steer").value

        def cost_func(u_flat):
            u = u_flat.reshape((N, 2))
            cost = 0.0
            cx, cy, cpsi, cv, ccte, cepsi = state
            
            for t in range(N):
                delta = u[t, 0]; a = u[t, 1]
                
                # cout principal
                cost += self.w_cte * (ccte**2)
                cost += self.w_epsi * (cepsi**2)
                cost += self.w_vel * ((cv - ref_v)**2)
                
                # cout actionneurs
                cost += self.w_delta * (delta**2)
                cost += self.w_acc * (a**2)
                
                # cout confort lissage
                if t > 0:
                    cost += self.w_ddelta * ((delta - u[t-1, 0])**2)
                    cost += self.w_dacc * ((a - u[t-1, 1])**2)
                
                # modele bicyclette cinematique
                f_x = coeffs[0]*cx**3 + coeffs[1]*cx**2 + coeffs[2]*cx + coeffs[3]
                psides = math.atan(3*coeffs[0]*cx**2 + 2*coeffs[1]*cx + coeffs[2])
                
                cx += cv * math.cos(cpsi) * dt
                cy += cv * math.sin(cpsi) * dt
                cpsi += (cv/L) * delta * dt
                cv += a * dt
                ccte = (f_x - cy) + (cv * math.sin(cepsi) * dt)
                cepsi = (cpsi - psides) + ((cv/L) * delta * dt)
            return cost

        bounds = [(-limit_steer, limit_steer), (-1.0, 1.0)] * N
        
        if self.prev_sol is None: init = np.zeros(2*N)
        else: init = np.roll(self.prev_sol, -2); init[-2:] = self.prev_sol[-2:]

        res = minimize(cost_func, init, method='SLSQP', bounds=bounds, 
                       options={'ftol': 1e-3, 'maxiter': 15, 'disp': False})
        
        self.prev_sol = res.x
        sol = res.x.reshape((N, 2))

        # reconstruction de la trajectoire predite pour affichage
        mpc_x, mpc_y = [], []
        if self.get_parameter("debug_predictions").value:
            cx, cy, cpsi, cv, ccte, cepsi = state
            for t in range(N):
                delta = sol[t, 0]
                a = sol[t, 1]
                cx += cv * math.cos(cpsi) * dt
                cy += cv * math.sin(cpsi) * dt
                cpsi += (cv/L) * delta * dt
                cv += a * dt
                mpc_x.append(cx)
                mpc_y.append(cy)

        return sol[0, 0], sol[0, 1], mpc_x, mpc_y 

    def publish_debug_points(self, pts):
        m = Marker(); m.header.frame_id = "prius"; m.header.stamp = self.get_clock().now().to_msg()
        m.type = Marker.POINTS; m.action = Marker.ADD
        m.scale.x = 0.2; m.scale.y = 0.2; m.color.a = 1.0; m.color.r = 1.0 
        for p in pts:
            pt = Point(); pt.x = float(p[0]); pt.y = float(p[1])
            m.points.append(pt)
        self.pub_pts.publish(m)

    def publish_poly(self, coeffs):
        msg = Path(); msg.header.frame_id = "prius"; msg.header.stamp = self.get_clock().now().to_msg()
        for x in np.arange(0, 20, 1.0):
            y = coeffs[0]*x**3 + coeffs[1]*x**2 + coeffs[2]*x + coeffs[3]
            p = PoseStamped(); p.header.frame_id = "prius"; p.header.stamp = msg.header.stamp
            p.pose.position.x = float(x); p.pose.position.y = float(y)
            msg.poses.append(p)
        self.pub_poly.publish(msg)

    def publish_pred(self, xs, ys):
        if not xs: return
        msg = Path()
        msg.header.frame_id = "prius"
        msg.header.stamp = self.get_clock().now().to_msg()
        
        for x, y in zip(xs, ys):
            p = PoseStamped()
            p.header.frame_id = "prius"
            p.header.stamp = msg.header.stamp
            p.pose.position.x = float(x)
            p.pose.position.y = float(y)
            msg.poses.append(p)
        
        self.pub_pred.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = MPCFinal()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    rclpy.shutdown()

if __name__ == "__main__":
    main()