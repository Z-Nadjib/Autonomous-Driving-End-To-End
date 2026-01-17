import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from nav_msgs.msg import Path
import matplotlib.pyplot as plt
import numpy as np
import math

class Dashboard(Node):
    def __init__(self):
        super().__init__("dashboard_node")
        
        # buffers de donnees
        self.path_x = []
        self.path_y = []
        
        # historiques pour les graphiques (fenetre glissante)
        self.hist_steer = []
        self.hist_thr = []
        self.hist_brake = []
        self.hist_v = []
        self.hist_cte = []
        
        # position voiture et prediction
        self.car_x = 0
        self.car_y = 0
        self.pred_x = []
        self.pred_y = []
        
        self.map_initialized = False

        # variables pour calculer la derivee du cte
        self.prev_cte = 0.0
        self.first_msg = True
        
        # subscriptions 
        # recupere le circuit une seule fois
        self.create_subscription(Path, "/road_path", self.path_cb, 10)
        
        # recupere toutes les donnees du mpc (20 hz)
        self.create_subscription(Float64MultiArray, "/mpc/telemetry", self.telemetry_cb, 10)


        # interface graphique
        self.init_plot()
        
        # timer d'animation
        self.timer = self.create_timer(0.1, self.update_plot)
        self.get_logger().info("DASHBOARD PRET. EN ATTENTE DE DONNEES...")

    def init_plot(self):
        plt.ion()
        self.fig, self.axs = plt.subplots(2, 2, figsize=(12, 9))
        self.fig.canvas.manager.set_window_title("ILIAR DASHBOARD - [Visualisation Decouplee]")
        
        # map
        self.ax_map = self.axs[0, 0]; self.ax_map.set_title("Carte Globale & Trajectoire")
        self.ln_path, = self.ax_map.plot([], [], 'k--', alpha=0.3, label='Route')
        self.ln_car, = self.ax_map.plot([], [], 'bo', markersize=8, label='Voiture')
        self.ln_pred, = self.ax_map.plot([], [], 'g-', linewidth=2, label='MPC Pred')
        self.ax_map.set_aspect('equal')
        self.ax_map.legend(loc='upper right')

        # commandes
        self.ax_cmd = self.axs[0, 1]; self.ax_cmd.set_title("Commandes (Volant / Gaz / Frein)")
        self.ln_st, = self.ax_cmd.plot([], [], 'r-', label='Steer (rad)', linewidth=1.5)
        self.ln_th, = self.ax_cmd.plot([], [], 'b-', label='Gaz (0-1)', alpha=0.6)
        self.ln_br, = self.ax_cmd.plot([], [], 'g-', label='Frein (Norm.)', alpha=0.6)
        self.ax_cmd.legend(loc='upper left'); self.ax_cmd.grid(True)
        self.ax_cmd.set_ylim(-1.5, 2.0) 

        # vitesse
        self.ax_vel = self.axs[1, 0]; self.ax_vel.set_title("Vitesse (m/s)")
        self.ln_vel, = self.ax_vel.plot([], [], 'm-', linewidth=2)
        self.ax_vel.set_ylim(0, 10); self.ax_vel.grid(True)

        # erreur laterale 
        self.ax_err = self.axs[1, 1]; self.ax_err.set_title("Erreur Laterale CTE (m)")
        self.ln_cte, = self.ax_err.plot([], [], 'k-', linewidth=1.5)
        self.ax_err.set_ylim(-8, 8); self.ax_err.grid(True)
        # zones de danger
        self.ax_err.axhspan(5, 8, color='red', alpha=0.1)
        self.ax_err.axhspan(-8, -5, color='red', alpha=0.1)

    def path_cb(self, msg):
        """Recoit la ligne centrale de la route"""
        if not self.path_x: 
            self.path_x = [p.pose.position.x for p in msg.poses]
            self.path_y = [p.pose.position.y for p in msg.poses]
            self.ln_path.set_data(self.path_x, self.path_y)
            
            # Auto-zoom initial sur tout le circuit
            if len(self.path_x) > 0:
                margin = 20
                self.ax_map.set_xlim(min(self.path_x)-margin, max(self.path_x)+margin)
                self.ax_map.set_ylim(min(self.path_y)-margin, max(self.path_y)+margin)
                self.map_initialized = True

    def telemetry_cb(self, msg):
        """Recoit le paquet de donnees brut du MPC et affiche les logs"""
        data = msg.data
        # Structure recue : [steer, thr, brake, v, cte, rx, ry, ryaw, mpc_preds...]
        
        steer = data[0]
        thr = data[1]
        brake_raw = data[2]
        brake_norm = brake_raw / 2500.0
        speed = data[3]
        cte = data[4]

        # calcul de la derivee du cte
        if self.first_msg:
            d_cte = 0.0
            self.first_msg = False
        else:
            d_cte = cte - self.prev_cte
        
        self.prev_cte = cte

        # log terminal
        # affiche les valeurs proprement formatees (2 chiffres apres la virgule)
        self.get_logger().info(
            f"STR: {steer:+.2f} rad | "
            f"GAZ: {thr:.2f} | "
            f"BRK: {brake_norm:.2f} | "
            f"SPD: {speed:.1f} m/s | "
            f"CTE: {cte:+.2f} m | "
            f"dCTE: {d_cte:+.3f}"
        )

        # mise a jour des historiques
        self.hist_steer.append(steer)
        self.hist_thr.append(thr)
        self.hist_brake.append(brake_norm) 
        self.hist_v.append(speed)
        self.hist_cte.append(cte)
        
        # garder seulement les 150 derniers points (fenetre glissante)

        limit = 150
        self.hist_steer = self.hist_steer[-limit:]
        self.hist_thr = self.hist_thr[-limit:]
        self.hist_brake = self.hist_brake[-limit:]
        self.hist_v = self.hist_v[-limit:]
        self.hist_cte = self.hist_cte[-limit:]
        
        # position voiture
        self.car_x = data[5]
        self.car_y = data[6]
        ryaw = data[7]
        
        # calcul de la ligne verte (transformation local -> global)
        # le mpc envoie des points relatifs a la voiture, le dashboard doit les placer sur la carte
        local_preds = data[8:]
        gx, gy = [], []
        c, s = math.cos(ryaw), math.sin(ryaw)
        
        # on parcourt les points par paires (x, y)
        for i in range(0, len(local_preds), 2):
            if i+1 < len(local_preds):
                lx, ly = local_preds[i], local_preds[i+1]
                # rotation + translation
                gx.append(self.car_x + (lx * c - ly * s))
                gy.append(self.car_y + (lx * s + ly * c))
        
        self.pred_x = gx
        self.pred_y = gy

    def update_plot(self):
        """Rafraichit l'interface graphique"""
        try:
            # detection d'interaction

            is_interacting = (self.fig.canvas.toolbar.mode != '')
            
            # update carte
            self.ln_car.set_data([self.car_x], [self.car_y])
            self.ln_pred.set_data(self.pred_x, self.pred_y)
            
            # update graphiques
            x = range(len(self.hist_steer))
            
            self.ln_st.set_data(x, self.hist_steer)
            self.ln_th.set_data(x, self.hist_thr)
            self.ln_br.set_data(x, self.hist_brake)
            
            self.ln_vel.set_data(x, self.hist_v)
            self.ln_cte.set_data(x, self.hist_cte)
            
            # gestion du cadrage (auto-scroll si pas d'interaction)
            if not is_interacting:
                n_points = len(x)
                limit_x = max(10, n_points)
                
                self.ax_cmd.set_xlim(0, limit_x)
                self.ax_vel.set_xlim(0, limit_x)
                self.ax_err.set_xlim(0, limit_x)
                
                # Note: On ne touche PAS au set_xlim de la map ici pour laisser le zoom libre
            
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
        except Exception: pass

def main(args=None):
    rclpy.init(args=args)
    node = Dashboard()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    rclpy.shutdown()

if __name__ == "__main__":
    main()