#! coding: utf-8

"""
suivre une trajectoire en utilisant un controleur pid

abonnements:
    - /dist_to_path (std_msgs/Float64): la distance a la trajectoire qu on veut minimiser

publications:
    - /audibot/throttle_cmd (std_msgs/Float64): la commande d accelerateur
    - /audibot/steering_cmd (std_msgs/Float64): la commande de direction

parametres:
    - target_dist_to_centerline (float): la distance qu on veut garder par rapport a la ligne centrale
    - Kp, Kd, Ki (float): gains du pid
    - throttle_val (float): commande de vitesse constante
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64

# class qui implemente le calcul mathematique du pid

class PID:
    """
    implementation simple du pid fournie par le prof
    """

    ''' initialisation des gains et des erreurs '''
    def __init__(self, gains):
        self.gains = gains.copy()
        self.errors = {"error": 0.0, "d_error": 0.0, "i_error": 0.0, "time": None}
        if not ("Kp" in gains and "Kd" in gains and "Ki" in gains):
            raise RuntimeError("Some keys are missing in the gains")

    ''' fonction pour remettre les erreurs a zero '''
    def reset(self):
        self.errors = {"error": 0.0, "d_error": 0.0, "i_error": 0.0, "time": None}

    ''' mise a jour du calcul pid a chaque instant t '''
    def update(self, time: rclpy.time.Time, error: float):
        prev_error = self.errors["error"]
        prev_time = self.errors["time"]
        
        # First call: initialize time and error
        ''' au premier appel on initialise juste le temps et l erreur sans calculer '''
        if prev_time is None:
            self.errors["error"], self.errors["time"] = error, time
            return False
        
        # Calculate Delta Time (dt) in seconds
        ''' calcul du temps ecoule depuis la derniere fois en secondes '''
        dt = (time - prev_time).nanoseconds * 1e-9
        if dt == 0:
            return False

        ''' mise a jour des valeurs actuelles dans le dictionnaire '''
        self.errors["error"] = error
        self.errors["time"] = time
        
        ''' calcul de l integrale somme des erreurs et de la derivee pente '''
        self.errors["i_error"] += dt * (prev_error + error) / 2.0
        self.errors["d_error"] = (error - prev_error) / dt
        return True

    ''' calcul de la commande finale selon la formule p i d '''
    @property
    def command(self):
        return (
            self.gains["Kp"] * self.errors["error"]
            + self.gains["Kd"] * self.errors["d_error"]
            + self.gains["Ki"] * self.errors["i_error"]
        )


# class principale du noeud ros2 qui fait office de conducteur

class PathFollower(Node):
    """
    Follow a path using a PID controller
    """

    ''' dans cette class on initialise les parametres ros, le pid et les communications '''
    ''' la methode control_callback est le cerveau qui recoit la distance et envoie les ordres '''

    def __init__(self):
        # on fait heriter de la classe node et on donne le nom path_follower
        super().__init__("path_follower")

        # --------------------  Declaration of ROS parameters --------------------
        ''' declaration des parametres modifiables via le launch file '''
        ''' target_dist_to_centerline est la cible a atteindre '''
        ''' kp kd ki sont les reglages de sensibilite du pid '''
        ''' throttle_val est la vitesse constante de la voiture '''
        
        self.declare_parameter("target_dist_to_centerline", 2.75)
        self.declare_parameter("Kp", -0.8)
        self.declare_parameter("Kd", -0.5)
        self.declare_parameter("Ki", 0.0)
        self.declare_parameter("throttle_val", 0.10)

        # --------------------  Initialize PID --------------------
        ''' on recupere les valeurs des parametres et on cree l objet pid '''
        gains = {
            "Kp": self.get_parameter("Kp").value,
            "Kd": self.get_parameter("Kd").value,
            "Ki": self.get_parameter("Ki").value
        }
        self.pid = PID(gains)

        # --------------------  Subscribers and Publishers --------------------
        ''' on s abonne au topic dist_to_path pour savoir ou on est '''
        ''' on cree les publishers pour controler le volant et l accelerateur '''
        
        self.sub_dist = self.create_subscription(Float64, "/dist_to_path", self.control_callback, 10)
        self.pub_steering = self.create_publisher(Float64, "/audibot/steering_cmd", 10)
        self.pub_throttle = self.create_publisher(Float64, "/audibot/throttle_cmd", 10)
        
        self.get_logger().info("PathFollower started with Live Logging!")

    # fonction appelee a chaque fois qu on recoit une nouvelle distance
    def control_callback(self, msg: Float64):
        ''' on met a jour les gains en temps reel si ils ont change '''
        Kp = self.get_parameter("Kp").value
        Kd = self.get_parameter("Kd").value
        Ki = self.get_parameter("Ki").value
        
        self.pid.gains["Kp"] = Kp
        self.pid.gains["Kd"] = Kd
        self.pid.gains["Ki"] = Ki
        throttle_val = self.get_parameter("throttle_val").value

        ''' on recupere la cible voulue et la distance actuelle recue par le message '''
        target_dist = self.get_parameter("target_dist_to_centerline").value
        current_dist = msg.data

        ''' calcul de l erreur c est la difference entre ce qu on veut et ce qu on a '''
        error = target_dist - current_dist

        ''' on donne l heure et l erreur au pid pour qu il calcule la correction '''
        now = self.get_clock().now()
        pid_ready = self.pid.update(now, error)

        if pid_ready:
            ''' on recupere la commande brute calculee par le pid '''
            raw_steering = self.pid.command
            
            ''' securite critique on limite l angle de braquage pour ne pas casser la simulation '''
            ''' on force la valeur a rester entre moins max_steer et plus max_steer '''
            max_steer = 1.2  # radians
            steering_cmd = max(min(raw_steering, max_steer), -max_steer)

            ''' on prepare les messages et on les envoie au robot '''
            msg_steer = Float64()
            msg_steer.data = float(steering_cmd)
            self.pub_steering.publish(msg_steer)

            msg_thr = Float64()
            msg_thr.data = float(throttle_val)
            self.pub_throttle.publish(msg_thr)

            # On affiche les infos importantes toutes les secondes (environ)
            # Sinon ça défile trop vite et c'est illisible.
            # (On triche un peu en utilisant throttle_duration_sec du logger ROS)
            
            ''' affichage des infos de debug dans le terminal pour surveiller le comportement '''
            self.get_logger().info(
                f"\n--- PID DEBUG ---"
                f"\n| Dist: {current_dist:.2f}m -> Target: {target_dist:.2f}m"
                f"\n| Erreur: {error:.4f}"
                f"\n| PID Sortie (Brute): {raw_steering:.4f}"
                f"\n| Volant (Limité): {steering_cmd:.4f}"
                f"\n| Gains: Kp={Kp:.2f} Kd={Kd:.2f}"
                f"\n-----------------",
                throttle_duration_sec=0.5  
            )


def main(args=None):
    ''' initialisation de ros et lancement du noeud '''
    rclpy.init(args=args)
    path_follower = PathFollower()
    try:
        rclpy.spin(path_follower)
    except KeyboardInterrupt:
        pass
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()