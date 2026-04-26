import pygame

from camera import PoseActionDetector
from game import KidRunGame


def main():
    pygame.init()
    detector = PoseActionDetector()

    try:
        game = KidRunGame(detector)
        game.run()
    finally:
        detector.close()
        pygame.quit()


if __name__ == "__main__":
    main()
