import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util


CANVAS_SIZE = 512  # px; physics coordinates, the dataset's states included, are pixels of this canvas
WALLS = [((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506))]
GOAL_POSE = (256.0, 256.0, np.pi / 4)  # x, y, angle of the green target T
DT = 0.01  # seconds per physics step
STEPS_PER_ACTION = 10  # physics steps: actions come at 10 Hz
K_P, K_V = 100, 20  # PD gains; K_V = 2 * sqrt(K_P) damps critically
ACTION_SCALE = 100  # px per unit of action


class PushT:
    def __init__(self, image_size=224):
        self.image_size = image_size
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = 0  # the block loses all velocity every step: it only moves while pushed
        for start, end in WALLS:
            wall = pymunk.Segment(self.space.static_body, start, end, radius=2)
            wall.color = pygame.Color("LightGray")
            self.space.add(wall)
        self.agent = self._add_agent(position=(256, 400))
        self.block = self._add_block(position=(400, 100), angle=0)
        self.goal_polygons = self._goal_polygons()

    def _add_agent(self, position):
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)  # moves at the velocity it is given; nothing pushes back
        body.position = position
        shape = pymunk.Circle(body, radius=15)
        shape.color = pygame.Color("RoyalBlue")
        self.space.add(body, shape)
        return body

    def _add_block(self, position, angle):
        """The T: a 120 x 30 px crossbar over a 30 x 90 px stem."""
        crossbar = [(-60, 30), (60, 30), (60, 0), (-60, 0)]
        stem = [(-15, 30), (-15, 120), (15, 120), (15, 30)]
        # The dataset was recorded with this T, mistakes included: replaying its actions with a solid T's mass
        # properties, or with friction, misses the recorded states by 10 to 240 px. The moment of inertia is twice the
        # crossbar's, as upstream computes the stem's from the crossbar's vertices: 3000, where a solid T's is 1932.
        body = pymunk.Body(1, 2 * pymunk.moment_for_poly(1, crossbar))
        # Frictionless: pymunk reads friction from shapes, which default to 0, and upstream sets it on the body instead.
        shapes = [pymunk.Poly(body, crossbar), pymunk.Poly(body, stem)]
        for shape in shapes:
            shape.color = pygame.Color("LightSlateGray")
        # Halfway between the parts' centres, as if they weighed the same; a solid T's is 4.3 px nearer the crossbar.
        body.center_of_gravity = (shapes[0].center_of_gravity + shapes[1].center_of_gravity) / 2
        body.position = position
        body.angle = angle
        self.space.add(body, *shapes)
        return body

    def _goal_polygons(self):
        """The T's polygons placed at GOAL_POSE, in pixels. The target is only drawn, never simulated."""
        x, y, angle = GOAL_POSE
        polygons = []
        for shape in self.block.shapes:  # the crossbar and the stem, with corners relative to the T's origin
            polygons.append([_round_point(corner.rotated(angle) + (x, y)) for corner in shape.get_vertices()])
        return polygons

    def set_state(self, state):
        agent_x, agent_y, block_x, block_y, block_angle, agent_vx, agent_vy = map(float, state)
        self.agent.position = agent_x, agent_y
        self.agent.velocity = agent_vx, agent_vy
        # Angle before position: pymunk turns a body about its centre of gravity, which for the T is 45 px from the
        # point `position` places, so turning it last would move that point off (block_x, block_y), by up to 90 px.
        self.block.angle = block_angle
        self.block.position = block_x, block_y
        self.space.step(DT)  # as upstream, which moves the agent by velocity * DT

    def get_state(self):
        return np.array((*self.agent.position, *self.block.position, self.block.angle % (2 * np.pi), *self.agent.velocity))

    def step(self, action):
        target = self.agent.position + action * ACTION_SCALE
        for _ in range(STEPS_PER_ACTION):
            acceleration = K_P * (target - self.agent.position) - K_V * self.agent.velocity
            self.agent.velocity += acceleration * DT
            self.space.step(DT)
        return self.get_state()

    @staticmethod
    def is_success(goal_state, state):
        """Upstream's criterion: agent and block positions jointly within 20 px, block angle within 20 degrees."""
        position_error = np.linalg.norm(goal_state[:4] - state[:4])
        angle_error = np.abs(goal_state[4] - state[4])
        angle_error = np.minimum(angle_error, 2 * np.pi - angle_error)
        return bool(position_error < 20 and angle_error < np.pi / 9)

    def render(self):
        """uint8 (image_size, image_size, 3): white table, green target, grey T, blue agent."""
        canvas = pygame.Surface((CANVAS_SIZE, CANVAS_SIZE))
        canvas.fill(pygame.Color("White"))
        for polygon in self.goal_polygons:
            pygame.draw.polygon(canvas, pygame.Color("LightGreen"), polygon)
        self.space.debug_draw(DrawOptions(canvas))
        image = pygame.surfarray.array3d(canvas).swapaxes(0, 1)  # surfarray indexes pixels as (x, y)
        # Drawn at 512 px and resized, as the dataset's frames were. Drawn at `image_size` directly, edges come out
        # hard, and to the official encoder that changes a frame as much as one action of motion does.
        return cv2.resize(image, (self.image_size, self.image_size))


class DrawOptions(pymunk.pygame_util.DrawOptions):
    """pymunk's pygame drawing, which it calls for each shape, with upstream's two changes, which the dataset's frames
    have: the agent and the T are filled 20% lighter than their colour and rimmed in it. The rest is pymunk's, quirks
    included."""

    def draw_circle(self, pos, angle, radius, outline_color, fill_color):
        center = _round_point(pos)
        pygame.draw.circle(self.surface, fill_color.as_int(), center, round(radius))
        pygame.draw.circle(self.surface, self._lighten(fill_color), center, round(radius - 4))

    def draw_polygon(self, verts, radius, outline_color, fill_color):
        pygame.draw.polygon(self.surface, self._lighten(fill_color), [_round_point(v) for v in verts])
        for a, b in zip(verts, verts[1:] + verts[:1]):
            self.draw_fat_segment(a, b, 2, fill_color, fill_color)  # upstream's outline: 4 px, whatever the radius

    @staticmethod
    def _lighten(color):
        return tuple(min(round(1.2 * channel), 255) for channel in color)


def _round_point(point):
    return round(point[0]), round(point[1])
