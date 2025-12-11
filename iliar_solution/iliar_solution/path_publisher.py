#! coding: utf-8

"""
Extract the road element from a gazebo world file and publish it. The world
file to be parsed is expected to be provided as an argument. For example, in
your xml launch file :


    <node pkg="..." exec="path_publisher" name="..." args="myfile.world">

Subscriptions:

Publications:
    - `/road_path` (nav_msgs/Path)


"""

# Standard imports
import sys
import xml.etree.ElementTree as ET

# External imports
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from std_msgs.msg import Header


# class pour la publication du chemin extrait du monde gazebo

class PathPublisher(Node):
    """
    Extract the road element from a gazebo world file and publish it as a
    nav_msgs/Path message
    """

    ''' noeud ros2 qui lit un fichier monde xml et publie les points de la route '''
    ''' dans cette class on parse le fichier, on stocke les points et on les publie '''
    ''' la methode parse_world_file s'occupe de la lecture xml '''
    ''' la methode publish_path s'occupe de la creation et l'envoi du message ros '''

    def __init__(self, world_file_path):
        # on fait heriter de la classe node et on initialise le noeud avec le nom 'path_publisher'
        super().__init__("path_publisher")

        ''' on initialise une liste vide pour stocker les coordonnees x y z '''
        self.road_points = []
        
        ''' on appelle la fonction de parsing avec le chemin du fichier recu en argument '''
        self.parse_world_file(world_file_path)

        ''' dans cette partie on initialise le publisher et le timer '''
        ''' on publie des messages de type path sur le topic road_path '''
        ''' on cree un timer pour executer publish_path 30 fois par seconde '''
        
        self.publisher_ = self.create_publisher(Path, "road_path", 1)
        self.timer_ = self.create_timer(1.0 / 30.0, self.publish_path)

    # la fonction pour parser le fichier xml
    def parse_world_file(self, world_file_path):
        """
        Parse the world file to get the road points
        """
        ''' on utilise la librairie elementtree pour charger et lire la structure xml '''
        tree = ET.parse(world_file_path)
        root = tree.getroot()

        # Iterate over the points of the road
        self.road_points = []
        
        ''' on itere sur les balises road trouvées dans le fichier '''
        for road in root.iter("road"):
            ''' pour chaque route on itere sur les balises point '''
            for point in road.iter("point"):
                # self.get_logger().info(f"Point: {point.text}")
                
                ''' on recupere le texte x y z, on le coupe aux espaces et on convertit en float '''
                ''' ensuite on ajoute le tuple x y z a notre liste road_points '''
                x, y, z = map(float, point.text.split(" "))
                self.road_points.append((x, y, z))
            # Only keep one road
            ''' on s'arrete apres la premiere route trouvee '''
            break

    # la fonction callback du timer pour publier
    def publish_path(self):
        """
        Publish the road path on a regular basis. This is triggered
        by a timer.
        """
        ''' on definit le frame de reference comme étant world '''
        base_frame = "world"
        
        ''' on cree l'objet path et on remplit son header avec le temps actuel '''
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = base_frame

        # Add the path points
        ''' dans cette partie on convertit notre liste de points simples en objets ros '''
        ''' pour chaque x y z on cree un posestamped avec la position et une orientation par defaut '''
        ''' on remplit la liste poses du message path '''
        path.poses = [
            PoseStamped(
                header=Header(stamp=path.header.stamp, frame_id=base_frame),
                pose=Pose(
                    position=Point(x=x, y=y, z=z),
                    orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
                ),
            )
            for x, y, z in self.road_points
        ]

        ''' on publie le message complet sur le topic '''
        self.publisher_.publish(path)


def main(args=None):
    """Instantiation node and class."""
    rclpy.init(args=args)

    # Get the world file to parse to publish the road path
    ''' on recupere le chemin du fichier monde depuis les arguments de la ligne de commande '''
    world_file = sys.argv[1]

    # Create the node
    ''' on instancie notre noeud avec le fichier monde '''
    path_publisher = PathPublisher(world_file)

    # Run
    ''' on lance la boucle principale ros '''
    try:
        rclpy.spin(path_publisher)
    except KeyboardInterrupt:
        pass

    # End
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()