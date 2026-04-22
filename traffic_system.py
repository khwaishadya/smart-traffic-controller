
import pygame
import random
import time
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# --- Configuration ---
SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 800
DASHBOARD_WIDTH = 300
SIM_WIDTH = SCREEN_WIDTH - DASHBOARD_WIDTH  # 700
FPS = 60

MIN_GREEN_TIME = 10
MAX_GREEN_TIME = 60
YELLOW_TIME = 3
GAP_THRESHOLD = 4.0  # 4 seconds gap
ZONE_LENGTH_PIXELS = 200
MAX_VEHICLES_IN_ZONE = 40
SIMULATION_SPEED_MULTIPLIER = 0.5  # Faster simulation (1 real sec = 2 sim secs)

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
ASPHALT = (45, 45, 45)
YELLOW_LINE = (255, 200, 0)
DARK_GRAY = (30, 30, 30)
RED = (220, 20, 20)
BRIGHT_RED = (255, 50, 50)
GREEN = (20, 220, 20)
YELLOW = (240, 200, 20)
BLUE_TRANS = (0, 100, 255, 60)
GREEN_TRANS = (0, 255, 100, 60)

# Directions mapping (Clockwise: N, E, S, W)
# 0: North (comes from top, goes down)
# 1: East (comes from right, goes left)
# 2: South (comes from bottom, goes up)
# 3: West (comes from left, goes right)
DIR_NAMES = ['North', 'East', 'South', 'West']

# Road dimensions
ROAD_WIDTH = 120
LANE_WIDTH = ROAD_WIDTH // 2  # 60
CENTER_X = SIM_WIDTH // 2  # 350
CENTER_Y = SCREEN_HEIGHT // 2  # 400

# Stop lines
STOP_LINES = {
    0: CENTER_Y - ROAD_WIDTH // 2, # North stops at top edge
    1: CENTER_X + ROAD_WIDTH // 2, # East stops at right edge
    2: CENTER_Y + ROAD_WIDTH // 2, # South stops at bottom edge
    3: CENTER_X - ROAD_WIDTH // 2  # West stops at left edge
}

def generate_training_data(num_samples=1000):
    vehicle_counts = np.random.randint(0, MAX_VEHICLES_IN_ZONE + 1, num_samples)
    noise = np.random.normal(0, 2, num_samples)
    green_durations = 10 + (vehicle_counts * 1.25) + noise
    green_durations = np.clip(green_durations, MIN_GREEN_TIME, MAX_GREEN_TIME)
    return pd.DataFrame({'vehicle_count': vehicle_counts, 'green_duration': green_durations})

def train_ml_model():
    print("Training ML model...")
    df = generate_training_data()
    X = df[['vehicle_count']]
    y = df['green_duration']
    model = LinearRegression()
    model.fit(X, y)
    print("Model trained.")
    return model

class Car:
    def __init__(self, direction, is_emergency=False):
        self.direction = direction
        self.is_emergency = is_emergency
        
        # Dimensions
        self.width = 24 if direction in [0, 2] else 48
        self.height = 48 if direction in [0, 2] else 24
        
        # Speed (pixels per frame)
        self.base_speed = 3 if not is_emergency else 5
        self.speed = self.base_speed
        
        # Random Car Color
        if self.is_emergency:
            self.color = (255, 255, 255) # White ambulance/police
        else:
            self.color = random.choice([(200, 30, 30), (30, 80, 200), (40, 180, 60), (200, 200, 200), (50, 50, 50), (220, 150, 20)])
            
        # Position
        if direction == 0: # North (top to bottom)
            self.x = CENTER_X - LANE_WIDTH + (LANE_WIDTH - self.width) // 2
            self.y = -self.height
        elif direction == 1: # East (right to left)
            self.x = SIM_WIDTH
            self.y = CENTER_Y - LANE_WIDTH + (LANE_WIDTH - self.height) // 2
        elif direction == 2: # South (bottom to top)
            self.x = CENTER_X + (LANE_WIDTH - self.width) // 2
            self.y = SCREEN_HEIGHT
        elif direction == 3: # West (left to right)
            self.x = -self.width
            self.y = CENTER_Y + (LANE_WIDTH - self.height) // 2

        self.passed_stop_line = False
        self.is_braking = False

    def update(self, cars, current_green_dir, light_state):
        stopping = False
        stop_line = STOP_LINES[self.direction]
        
        # Track if passed stop line
        if self.direction == 0 and self.y > stop_line: self.passed_stop_line = True
        elif self.direction == 1 and self.x + self.width < stop_line: self.passed_stop_line = True
        elif self.direction == 2 and self.y + self.height < stop_line: self.passed_stop_line = True
        elif self.direction == 3 and self.x > stop_line: self.passed_stop_line = True

        if not self.passed_stop_line:
            # Stop for red/yellow
            if current_green_dir != self.direction or light_state == 'YELLOW':
                dist_to_stop = 0
                if self.direction == 0: dist_to_stop = stop_line - (self.y + self.height)
                elif self.direction == 1: dist_to_stop = self.x - stop_line
                elif self.direction == 2: dist_to_stop = self.y - stop_line
                elif self.direction == 3: dist_to_stop = stop_line - (self.x + self.width)
                
                if 0 < dist_to_stop < 60:
                    stopping = True

        # Check collision with car ahead
        for car in cars:
            if car != self and car.direction == self.direction:
                dist = 0
                if self.direction == 0 and car.y > self.y: dist = car.y - (self.y + self.height)
                elif self.direction == 1 and car.x < self.x: dist = self.x - (car.x + car.width)
                elif self.direction == 2 and car.y < self.y: dist = self.y - (car.y + car.height)
                elif self.direction == 3 and car.x > self.x: dist = car.x - (self.x + self.width)
                
                if 0 < dist < 20:
                    stopping = True

        if stopping:
            self.speed = 0
            self.is_braking = True
        else:
            self.speed = self.base_speed
            self.is_braking = False

        # Move
        if self.direction == 0: self.y += self.speed
        elif self.direction == 1: self.x -= self.speed
        elif self.direction == 2: self.y -= self.speed
        elif self.direction == 3: self.x += self.speed

    def draw(self, surface):
        # Draw main body
        rect = pygame.Rect(self.x, self.y, self.width, self.height)
        pygame.draw.rect(surface, self.color, rect, border_radius=6)
        
        # Details based on direction
        win_color = (20, 20, 30)
        headlight = (255, 255, 200)
        taillight = BRIGHT_RED if self.is_braking else (100, 0, 0)
        
        if self.direction in [0, 2]: # Vertical
            # Windshields
            pygame.draw.rect(surface, win_color, (self.x + 3, self.y + 10, self.width - 6, 12))
            pygame.draw.rect(surface, win_color, (self.x + 3, self.y + self.height - 15, self.width - 6, 8))
            
            # Lights
            if self.direction == 0: # Going down
                # Headlights (bottom)
                pygame.draw.circle(surface, headlight, (self.x + 5, self.y + self.height - 2), 3)
                pygame.draw.circle(surface, headlight, (self.x + self.width - 5, self.y + self.height - 2), 3)
                # Taillights (top)
                pygame.draw.circle(surface, taillight, (self.x + 5, self.y + 2), 3)
                pygame.draw.circle(surface, taillight, (self.x + self.width - 5, self.y + 2), 3)
            else: # Going up
                pygame.draw.circle(surface, headlight, (self.x + 5, self.y + 2), 3)
                pygame.draw.circle(surface, headlight, (self.x + self.width - 5, self.y + 2), 3)
                pygame.draw.circle(surface, taillight, (self.x + 5, self.y + self.height - 2), 3)
                pygame.draw.circle(surface, taillight, (self.x + self.width - 5, self.y + self.height - 2), 3)
        
        else: # Horizontal
            pygame.draw.rect(surface, win_color, (self.x + 10, self.y + 3, 12, self.height - 6))
            pygame.draw.rect(surface, win_color, (self.x + self.width - 15, self.y + 3, 8, self.height - 6))
            
            if self.direction == 1: # Going left
                # Headlights (left)
                pygame.draw.circle(surface, headlight, (self.x + 2, self.y + 5), 3)
                pygame.draw.circle(surface, headlight, (self.x + 2, self.y + self.height - 5), 3)
                # Taillights (right)
                pygame.draw.circle(surface, taillight, (self.x + self.width - 2, self.y + 5), 3)
                pygame.draw.circle(surface, taillight, (self.x + self.width - 2, self.y + self.height - 5), 3)
            else: # Going right
                pygame.draw.circle(surface, headlight, (self.x + self.width - 2, self.y + 5), 3)
                pygame.draw.circle(surface, headlight, (self.x + self.width - 2, self.y + self.height - 5), 3)
                pygame.draw.circle(surface, taillight, (self.x + 2, self.y + 5), 3)
                pygame.draw.circle(surface, taillight, (self.x + 2, self.y + self.height - 5), 3)

        if self.is_emergency:
            # Flashing lights on roof
            flash = RED if pygame.time.get_ticks() % 300 < 150 else (50, 50, 255)
            if self.direction in [0, 2]:
                pygame.draw.rect(surface, flash, (self.x + 4, self.y + self.height//2 - 2, self.width - 8, 4))
            else:
                pygame.draw.rect(surface, flash, (self.x + self.width//2 - 2, self.y + 4, 4, self.height - 8))

    def is_in_zone(self):
        if self.passed_stop_line: return False
        stop_line = STOP_LINES[self.direction]
        if self.direction == 0: return stop_line - ZONE_LENGTH_PIXELS <= self.y + self.height <= stop_line
        elif self.direction == 1: return stop_line <= self.x <= stop_line + ZONE_LENGTH_PIXELS
        elif self.direction == 2: return stop_line <= self.y <= stop_line + ZONE_LENGTH_PIXELS
        elif self.direction == 3: return stop_line - ZONE_LENGTH_PIXELS <= self.x + self.width <= stop_line
        return False

class TrafficSystem:
    def __init__(self, model):
        self.model = model
        self.cars = []
        self.active_dir = 0 # 0:N, 1:E, 2:S, 3:W (Round Robin)
        self.state = 'GREEN' # 'GREEN' or 'YELLOW'
        self.timer = 0
        self.last_tick = pygame.time.get_ticks()
        
        # Metrics
        self.gap_timer = 0.0
        self.initial_vehicle_count = 0
        self.ml_predicted_time = 0
        self.emergency_override = False
        self.gap_triggered = False
        
        # Build environment surface once
        self.env_surface = pygame.Surface((SIM_WIDTH, SCREEN_HEIGHT))
        self.build_environment()
        
        self.predict_next_green()

    def build_environment(self):
        # Base grass
        self.env_surface.fill((34, 139, 34)) # Forest Green
        
        # Procedural greenery (trees/bushes)
        for _ in range(300):
            x = random.randint(0, SIM_WIDTH)
            y = random.randint(0, SCREEN_HEIGHT)
            # Don't draw trees on the road
            if (CENTER_X - ROAD_WIDTH//2 - 20 < x < CENTER_X + ROAD_WIDTH//2 + 20) or \
               (CENTER_Y - ROAD_WIDTH//2 - 20 < y < CENTER_Y + ROAD_WIDTH//2 + 20):
                continue
            
            radius = random.randint(8, 25)
            color = random.choice([(25, 100, 25), (40, 160, 40), (20, 80, 20)])
            pygame.draw.circle(self.env_surface, color, (x, y), radius)

        # Asphalt roads
        pygame.draw.rect(self.env_surface, ASPHALT, (CENTER_X - ROAD_WIDTH//2, 0, ROAD_WIDTH, SCREEN_HEIGHT))
        pygame.draw.rect(self.env_surface, ASPHALT, (0, CENTER_Y - ROAD_WIDTH//2, SIM_WIDTH, ROAD_WIDTH))
        
        # Center Intersection (plain asphalt)
        pygame.draw.rect(self.env_surface, ASPHALT, (CENTER_X - ROAD_WIDTH//2, CENTER_Y - ROAD_WIDTH//2, ROAD_WIDTH, ROAD_WIDTH))

        # Lane markings
        # Double yellow lines
        pygame.draw.line(self.env_surface, YELLOW_LINE, (CENTER_X - 2, 0), (CENTER_X - 2, CENTER_Y - ROAD_WIDTH//2), 2)
        pygame.draw.line(self.env_surface, YELLOW_LINE, (CENTER_X + 2, 0), (CENTER_X + 2, CENTER_Y - ROAD_WIDTH//2), 2)
        
        pygame.draw.line(self.env_surface, YELLOW_LINE, (CENTER_X - 2, CENTER_Y + ROAD_WIDTH//2), (CENTER_X - 2, SCREEN_HEIGHT), 2)
        pygame.draw.line(self.env_surface, YELLOW_LINE, (CENTER_X + 2, CENTER_Y + ROAD_WIDTH//2), (CENTER_X + 2, SCREEN_HEIGHT), 2)
        
        pygame.draw.line(self.env_surface, YELLOW_LINE, (0, CENTER_Y - 2), (CENTER_X - ROAD_WIDTH//2, CENTER_Y - 2), 2)
        pygame.draw.line(self.env_surface, YELLOW_LINE, (0, CENTER_Y + 2), (CENTER_X - ROAD_WIDTH//2, CENTER_Y + 2), 2)
        
        pygame.draw.line(self.env_surface, YELLOW_LINE, (CENTER_X + ROAD_WIDTH//2, CENTER_Y - 2), (SIM_WIDTH, CENTER_Y - 2), 2)
        pygame.draw.line(self.env_surface, YELLOW_LINE, (CENTER_X + ROAD_WIDTH//2, CENTER_Y + 2), (SIM_WIDTH, CENTER_Y + 2), 2)

        # White stop lines
        pygame.draw.rect(self.env_surface, WHITE, (CENTER_X - ROAD_WIDTH//2, STOP_LINES[0] - 4, ROAD_WIDTH//2, 4))
        pygame.draw.rect(self.env_surface, WHITE, (CENTER_X, STOP_LINES[2], ROAD_WIDTH//2, 4))
        pygame.draw.rect(self.env_surface, WHITE, (STOP_LINES[1], CENTER_Y - ROAD_WIDTH//2, 4, ROAD_WIDTH//2))
        pygame.draw.rect(self.env_surface, WHITE, (STOP_LINES[3] - 4, CENTER_Y, 4, ROAD_WIDTH//2))

    def predict_next_green(self):
        # Count cars in zone for active dir
        count = sum(1 for c in self.cars if c.direction == self.active_dir and c.is_in_zone())
        self.initial_vehicle_count = count
        self.gap_timer = 0.0
        self.gap_triggered = False
        
        # Check for emergency
        emergency_dirs = [c.direction for c in self.cars if c.is_emergency and not c.passed_stop_line]
        if emergency_dirs:
            if self.active_dir not in emergency_dirs:
                self.active_dir = emergency_dirs[0]
                # Re-count for new active dir
                count = sum(1 for c in self.cars if c.direction == self.active_dir and c.is_in_zone())
                self.initial_vehicle_count = count
            self.emergency_override = True
            self.ml_predicted_time = MAX_GREEN_TIME
            self.timer = MAX_GREEN_TIME
            return

        self.emergency_override = False
        count = min(count, MAX_VEHICLES_IN_ZONE)
        
        df_pred = pd.DataFrame({'vehicle_count': [count]})
        prediction = self.model.predict(df_pred)[0]
        self.ml_predicted_time = np.clip(prediction, MIN_GREEN_TIME, MAX_GREEN_TIME)
        self.timer = self.ml_predicted_time

    def update(self):
        # Spawn cars
        for d in range(4):
            if random.random() < 0.015: # 1.5% chance per frame per lane
                is_emergency = random.random() < 0.02
                clear = True
                for c in self.cars:
                    if c.direction == d and not c.passed_stop_line:
                        if d == 0 and c.y < 50: clear = False
                        elif d == 1 and c.x > SIM_WIDTH - 50: clear = False
                        elif d == 2 and c.y > SCREEN_HEIGHT - 50: clear = False
                        elif d == 3 and c.x < 50: clear = False
                if clear:
                    self.cars.append(Car(d, is_emergency))

        # Check gap detection
        now = pygame.time.get_ticks()
        dt_real = (now - self.last_tick) / 1000.0
        dt_sim = dt_real / SIMULATION_SPEED_MULTIPLIER
        self.last_tick = now
        
        self.timer -= dt_sim
        
        if self.state == 'GREEN':
            # Check if there is any car moving in the active direction inside the intersection or about to cross
            car_active = False
            for c in self.cars:
                if c.direction == self.active_dir:
                    # If passed stop line but still near intersection, it's active
                    if c.passed_stop_line:
                        if c.direction == 0 and c.y < CENTER_Y + ROAD_WIDTH: car_active = True
                        elif c.direction == 1 and c.x > CENTER_X - ROAD_WIDTH: car_active = True
                        elif c.direction == 2 and c.y > CENTER_Y - ROAD_WIDTH: car_active = True
                        elif c.direction == 3 and c.x < CENTER_X + ROAD_WIDTH: car_active = True
                    # If very close to stop line and moving
                    elif c.speed > 0:
                        stop_line = STOP_LINES[c.direction]
                        if c.direction == 0 and stop_line - c.y < 40: car_active = True
                        elif c.direction == 1 and c.x - stop_line < 40: car_active = True
                        elif c.direction == 2 and c.y - stop_line < 40: car_active = True
                        elif c.direction == 3 and stop_line - c.x < 40: car_active = True

            if car_active:
                self.gap_timer = 0.0
            else:
                self.gap_timer += dt_sim

            if self.gap_timer >= GAP_THRESHOLD and self.timer > 0 and not self.emergency_override:
                self.gap_triggered = True
                self.timer = 0 # Force switch

            if self.timer <= 0:
                self.state = 'YELLOW'
                self.timer = YELLOW_TIME

        elif self.state == 'YELLOW':
            if self.timer <= 0:
                # Balanced Round Robin: 0 -> 1 -> 2 -> 3
                emergency_dirs = [c.direction for c in self.cars if c.is_emergency and not c.passed_stop_line]
                if emergency_dirs:
                    self.active_dir = emergency_dirs[0]
                else:
                    self.active_dir = (self.active_dir + 1) % 4
                
                self.state = 'GREEN'
                self.predict_next_green()

        for car in self.cars:
            car.update(self.cars, self.active_dir, self.state)
            
        self.cars = [c for c in self.cars if -100 < c.x < SIM_WIDTH + 100 and -100 < c.y < SCREEN_HEIGHT + 100]

    def draw(self, surface, font):
        # Draw background environment
        surface.blit(self.env_surface, (0,0))
        
        # Draw detection zones
        zone_surf = pygame.Surface((SIM_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        def draw_zone(d, rect):
            color = GREEN_TRANS if self.active_dir == d else BLUE_TRANS
            pygame.draw.rect(zone_surf, color, rect)
            pygame.draw.rect(surface, WHITE, rect, 1) # outline

        draw_zone(0, (CENTER_X - LANE_WIDTH, STOP_LINES[0] - ZONE_LENGTH_PIXELS, LANE_WIDTH, ZONE_LENGTH_PIXELS))
        draw_zone(1, (STOP_LINES[1], CENTER_Y - LANE_WIDTH, ZONE_LENGTH_PIXELS, LANE_WIDTH))
        draw_zone(2, (CENTER_X, STOP_LINES[2], LANE_WIDTH, ZONE_LENGTH_PIXELS))
        draw_zone(3, (STOP_LINES[3] - ZONE_LENGTH_PIXELS, CENTER_Y, ZONE_LENGTH_PIXELS, LANE_WIDTH))
        surface.blit(zone_surf, (0,0))
        
        # Draw Traffic Light Poles (Realistic)
        def draw_pole(d, pos):
            x, y = pos
            # Pole base
            pygame.draw.rect(surface, (20, 20, 20), (x - 12, y - 30, 24, 60), border_radius=4)
            # Lights
            c_r = RED if (self.active_dir != d or self.state == 'YELLOW' and self.active_dir != d) else (50, 0, 0)
            if self.active_dir != d and self.state == 'YELLOW': c_r = RED # other lanes red during yellow
            if self.active_dir == d and self.state == 'YELLOW': c_r = (50, 0, 0)
            
            c_y = YELLOW if self.active_dir == d and self.state == 'YELLOW' else (50, 50, 0)
            c_g = GREEN if self.active_dir == d and self.state == 'GREEN' else (0, 50, 0)
            
            if d in [0, 2]: # vertical oriented poles
                pygame.draw.circle(surface, c_r, (x, y - 18), 7)
                pygame.draw.circle(surface, c_y, (x, y), 7)
                pygame.draw.circle(surface, c_g, (x, y + 18), 7)
            else: # horizontal oriented poles (draw them same for simplicity)
                pygame.draw.circle(surface, c_r, (x, y - 18), 7)
                pygame.draw.circle(surface, c_y, (x, y), 7)
                pygame.draw.circle(surface, c_g, (x, y + 18), 7)
                
            # Add countdown text above active green light
            if self.active_dir == d and self.state == 'GREEN':
                time_text = font.render(f"{int(max(0, self.timer))}", True, WHITE)
                text_rect = time_text.get_rect(center=(x, y - 45))
                surface.blit(time_text, text_rect)

        # Corners
        draw_pole(0, (CENTER_X - ROAD_WIDTH//2 - 20, CENTER_Y - ROAD_WIDTH//2 - 20))
        draw_pole(1, (CENTER_X + ROAD_WIDTH//2 + 20, CENTER_Y - ROAD_WIDTH//2 - 20))
        draw_pole(2, (CENTER_X + ROAD_WIDTH//2 + 20, CENTER_Y + ROAD_WIDTH//2 + 20))
        draw_pole(3, (CENTER_X - ROAD_WIDTH//2 - 20, CENTER_Y + ROAD_WIDTH//2 + 20))

        # Draw cars
        for car in self.cars:
            car.draw(surface)

def draw_dashboard(surface, sys, font, large_font):
    dash_rect = pygame.Rect(SIM_WIDTH, 0, DASHBOARD_WIDTH, SCREEN_HEIGHT)
    pygame.draw.rect(surface, DARK_GRAY, dash_rect)
    pygame.draw.line(surface, WHITE, (SIM_WIDTH, 0), (SIM_WIDTH, SCREEN_HEIGHT), 2)
    
    y_offset = 20
    title = large_font.render("SMART TRAFFIC", True, WHITE)
    surface.blit(title, (SIM_WIDTH + 20, y_offset))
    y_offset += 50
    
    # Active light
    text = large_font.render(f"Light: {DIR_NAMES[sys.active_dir]}", True, GREEN if sys.state == 'GREEN' else YELLOW)
    surface.blit(text, (SIM_WIDTH + 20, y_offset))
    y_offset += 40
    
    text = font.render(f"State: {sys.state}", True, WHITE)
    surface.blit(text, (SIM_WIDTH + 20, y_offset))
    y_offset += 30
    
    text = font.render(f"Timer: {max(0, sys.timer):.1f}s", True, WHITE)
    surface.blit(text, (SIM_WIDTH + 20, y_offset))
    y_offset += 50
    
    # Emergency
    if sys.emergency_override:
        em_text = large_font.render("🚨 EMERGENCY 🚨", True, BRIGHT_RED)
        surface.blit(em_text, (SIM_WIDTH + 20, y_offset))
        y_offset += 40
        
    # ML Stats
    stat_title = large_font.render("ML Metrics", True, (150, 150, 255))
    surface.blit(stat_title, (SIM_WIDTH + 20, y_offset))
    y_offset += 35
    
    info1 = font.render(f"Initial Cars: {sys.initial_vehicle_count}", True, WHITE)
    surface.blit(info1, (SIM_WIDTH + 20, y_offset))
    y_offset += 30
    
    info2 = font.render(f"Predicted Time: {sys.ml_predicted_time:.1f}s", True, WHITE)
    surface.blit(info2, (SIM_WIDTH + 20, y_offset))
    y_offset += 50
    
    # Gap Status
    gap_title = large_font.render("200m Zone Status", True, (150, 255, 150))
    surface.blit(gap_title, (SIM_WIDTH + 20, y_offset))
    y_offset += 35
    
    status_text = "Active & Populated"
    status_color = GREEN
    if sys.gap_triggered:
        status_text = "Gap >4s! Switching."
        status_color = YELLOW
    elif sys.state == 'YELLOW':
        status_text = "Transitioning..."
        status_color = YELLOW
        
    s_render = font.render(f"Status: {status_text}", True, status_color)
    surface.blit(s_render, (SIM_WIDTH + 20, y_offset))
    y_offset += 30
    
    gap_remaining = max(0.0, 4.0 - sys.gap_timer)
    
    if gap_remaining < 4.0 and gap_remaining > 0:
        g_render = font.render(f"Gap Timer: {gap_remaining:.1f}s", True, YELLOW)
    elif gap_remaining == 0:
        g_render = font.render(f"Gap Timer: 0.0s", True, RED)
    else:
        g_render = font.render(f"Gap Timer: 4.0s (Waiting)", True, WHITE)
        
    surface.blit(g_render, (SIM_WIDTH + 20, y_offset))
    
    # Draw gap progress bar shrinking
    pygame.draw.rect(surface, (100,100,100), (SIM_WIDTH + 20, y_offset + 30, 200, 10))
    if gap_remaining > 0:
        fill_width = int((gap_remaining / 4.0) * 200)
        pygame.draw.rect(surface, YELLOW if gap_remaining < 4.0 else GREEN, (SIM_WIDTH + 20, y_offset + 30, fill_width, 10))
    y_offset += 70
    
    # Vehicle counts
    counts_title = large_font.render("Live Zone Cars", True, WHITE)
    surface.blit(counts_title, (SIM_WIDTH + 20, y_offset))
    y_offset += 35
    
    counts = {d: sum(1 for c in sys.cars if c.direction == d and c.is_in_zone()) for d in range(4)}
    for d in range(4):
        color = GREEN if d == sys.active_dir else WHITE
        c_text = font.render(f"{DIR_NAMES[d]}: {counts[d]}", True, color)
        surface.blit(c_text, (SIM_WIDTH + 20, y_offset))
        y_offset += 30

def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Realistic Smart Traffic Simulation")
    
    model = train_ml_model()
    sys = TrafficSystem(model)
    
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Segoe UI", 20)
    large_font = pygame.font.SysFont("Segoe UI", 26, bold=True)
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                
        sys.update()
        
        sys.draw(screen, font)
        draw_dashboard(screen, sys, font, large_font)
        
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')
    main()
```

