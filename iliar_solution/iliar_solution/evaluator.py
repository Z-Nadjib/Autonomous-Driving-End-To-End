# ! coding: utf8

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import os
import datetime
import sys
import signal

# On augmente la limite de recursion pour matplotlib si besoin
sys.setrecursionlimit(2000)

class Evaluator(Node):
    def __init__(self):
        super().__init__('evaluator')

        self.declare_parameter('circuit_name', 'default_circuit')
        self.circuit_name = self.get_parameter('circuit_name').value
        
        # Donnees completes (pour la sauvegarde finale)
        self.distances = [] 
        self.ctes = []      
        self.current_distance = 0.0
        self.is_saving = False # Verrou pour eviter double sauvegarde

        self.create_subscription(Float64, '/traveled_distance/data', self.dist_cb, 10)
        self.create_subscription(Float64, '/dist_to_path/data', self.cte_cb, 10)

        # CONFIGURATION GRAPHIQUE LIVE
        plt.ion() 
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.ax.set_title(f"LIVE MONITORING (200 derniers points) - {self.circuit_name}")
        self.ax.set_xlabel("Distance (m)")
        self.ax.set_ylabel("Erreur CTE (m)")
        self.ax.grid(True)
        # On trace en pointille pour le live
        self.line, = self.ax.plot([], [], 'b--', linewidth=1)
        self.ax.axhspan(-2.5, 2.5, color='green', alpha=0.1, label='Zone Ideale')
        
        # Timer graphique (10Hz)
        self.timer = self.create_timer(0.1, self.update_plot)
        
        self.get_logger().info(f"Evaluator Pret. Circuit: {self.circuit_name}")

    def dist_cb(self, msg):
        self.current_distance = msg.data

    def cte_cb(self, msg):
        self.ctes.append(msg.data)
        self.distances.append(self.current_distance)

    def update_plot(self):
        # OPTIMISATION MAJEURE : On n affiche que les N derniers points en live
        # Cela empeche le lag qui cause le crash au Ctrl+C
        WINDOW_SIZE = 200 
        
        if not self.ctes: return
        
        try:
            # On coupe les listes pour l affichage seulement
            disp_dist = self.distances[-WINDOW_SIZE:]
            disp_cte = self.ctes[-WINDOW_SIZE:]
            
            self.line.set_xdata(disp_dist)
            self.line.set_ydata(disp_cte)
            
            self.ax.relim()
            self.ax.autoscale_view()
            
            # Pause tres courte pour laisser respirer l UI
            self.fig.canvas.draw_idle()
            self.fig.canvas.start_event_loop(0.001)
        except Exception:
            pass

    def save_results(self):
        if self.is_saving: return
        self.is_saving = True
        
        print(f"\n[Evaluator] --- SAUVEGARDE FINALE ({len(self.ctes)} points) ---", flush=True)
        
        if not self.ctes:
            print("[Evaluator] Pas de donnees a sauvegarder.")
            return

        # Chemins
        base_log_dir = os.path.join(os.environ['HOME'], 'iliar_logs')
        circuit_dir = os.path.join(base_log_dir, self.circuit_name)
        os.makedirs(circuit_dir, exist_ok=True)

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        report_path = os.path.join(circuit_dir, f"attempt_{timestamp}_report.txt")
        plot_path = os.path.join(circuit_dir, f"attempt_{timestamp}_plot.png")

        # Conversion Numpy
        ctes_np = np.array(self.ctes)
        dists_np = np.array(self.distances)
        total_dist = self.distances[-1] if self.distances else 0.0

        # 1. Ecriture Rapport TXT
        try:
            with open(report_path, 'w') as f:
                f.write("=== RAPPORT D'EVALUATION ===\n")
                f.write(f"Date: {timestamp}\n")
                f.write(f"Circuit: {self.circuit_name}\n")
                f.write(f"Total Distance: {total_dist:.2f} m\n")
                f.write(f"Samples: {len(ctes_np)}\n")
                f.write("----------------------------\n")
                f.write(f"CTE Min:      {np.min(ctes_np):.4f} m\n")
                f.write(f"CTE Max:      {np.max(ctes_np):.4f} m\n")
                f.write(f"CTE Avg:      {np.mean(ctes_np):.4f} m\n")
                f.write(f"CTE Std Dev:  {np.std(ctes_np):.4f} m\n")
            print(f"[Evaluator] TXT OK : {report_path}")
        except Exception as e:
            print(f"[Evaluator] Erreur TXT : {e}")

        # 2. Generation Graphique COMPLET (Offline)
        # On n utilise PAS la fenetre live pour ca (elle est peut etre plantee)
        # On cree une nouvelle figure invisible juste pour la sauvegarde
        try:
            plt.ioff() # Mode non interactif pour la sauvegarde
            fig_final = plt.figure(figsize=(12, 6))
            ax_final = fig_final.add_subplot(111)
            
            ax_final.plot(dists_np, ctes_np, 'b-', linewidth=1, label='Trajectoire')
            ax_final.set_title(f"Rapport Complet - {self.circuit_name}")
            ax_final.set_xlabel("Distance (m)")
            ax_final.set_ylabel("Erreur CTE (m)")
            ax_final.axhspan(-2.5, 2.5, color='green', alpha=0.1, label='Zone Ideale')
            ax_final.grid(True)
            ax_final.legend()
            
            fig_final.savefig(plot_path, dpi=100)
            plt.close(fig_final) # On libere la memoire
            print(f"[Evaluator] PNG OK : {plot_path}")
        except Exception as e:
            print(f"[Evaluator] Erreur PNG : {e}")


def main(args=None):
    rclpy.init(args=args)
    node = Evaluator()

    # Gestionnaire de signal personnalise pour intercepter Ctrl+C proprement
    def signal_handler(sig, frame):
        print("\n[Evaluator] Interception Ctrl+C ! Sauvegarde forcee...", flush=True)
        node.save_results()
        # On laisse ROS s eteindre apres
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, signal_handler)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"[Evaluator] Erreur Runtime : {e}")
    finally:
        # Filet de securite : si le signal handler a rate, on essaye encore
        if not node.is_saving:
            node.save_results()
            
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("[Evaluator] Termine.")

if __name__ == '__main__':
    main()