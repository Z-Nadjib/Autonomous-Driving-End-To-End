# ! coding: utf8

"""
This node computes scores from an input temporal serie of float numbers.

Subscriptions:
    - /serie (std_msgs/Float64): Input temporal serie of float numbers.

Publications:
    - /min (std_msgs/Float64): Minimum value of the serie.
    - /max (std_msgs/Float64): Maximum value of the serie.
    - /avg (std_msgs/Float64): Mavg value of the serie.
"""

# External imports
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64


class Statistics:
    """
    cette classe sert de boite a outils pour garder une trace des stats
    elle ne depend pas de ros c est juste des maths simples
    """

    def __init__(self):
        # on initialise tout a None ou 0 pour commencer propre
        self.min = None
        self.max = None
        self.avg = None
        self.count = 0
        self.sum = 0

    def update(self, value):
        # si c est la premiere fois qu on recoit une valeur ou si on a trouve un nouveau min
        # on met a jour le minimum
        if self.min is None or value < self.min:
            self.min = value
        
        # pareil pour le maximum si la valeur est plus grande que ce qu on a vu avant
        if self.max is None or value > self.max:
            self.max = value
            
        # on compte combien de donnees on a recu pour faire la moyenne apres
        self.count += 1
        self.sum += value
        
        # diviser la somme par le nombre total nous donne la moyenne courante
        self.avg = self.sum / self.count


class Scorer(Node):
    """
    le noeud ros qui va ecouter les donnees et publier les stats
    """

    def __init__(self):
        super().__init__("scorer")

        # on cree une instance de notre classe de stats
        self.statistics = Statistics()

        # ici on cree les publishers pour envoyer les resultats sur le reseau
        self.pub_min = self.create_publisher(Float64, "/min", 1)
        self.pub_max = self.create_publisher(Float64, "/max", 1)
        self.pub_avg = self.create_publisher(Float64, "/avg", 1)

        # et la on s abonne au topic qui envoie les series de nombres
        # des qu un message arrive la fonction on_value sera appelee
        self.serie_sub = self.create_subscription(
            msg_type=Float64,
            topic="/serie",
            callback=self.on_value,
            qos_profile=1,
        )

    def on_value(self, msg: Float64):
        # on recupere la valeur brute du message
        value = msg.data

        # on donne cette valeur a notre objet stats pour qu il fasse ses calculs
        self.statistics.update(value)

        # et maintenant on publie les resultats mis a jour pour que tout le monde puisse les voir
        # on convertit bien en Float64 message ros
        self.pub_min.publish(Float64(data=self.statistics.min))
        self.pub_max.publish(Float64(data=self.statistics.max))
        self.pub_avg.publish(Float64(data=self.statistics.avg))


def main(args=None):
    """Instantiation node and class."""
    rclpy.init(args=args)

    # on demarre le noeud
    scorer = Scorer()

    # et on le laisse tourner tant qu on ne l arrete pas
    try:
        rclpy.spin(scorer)
    except KeyboardInterrupt:
        pass

    scorer.try_shutdown()


if __name__ == "__main__":
    main()
