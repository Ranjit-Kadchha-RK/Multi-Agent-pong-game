import pygame, sys, random, pickle, os
import numpy as np

class RLAgent:
    def __init__(self, filename):
        self.filename = filename
        self.q_table = self.load_data() 
        self.lr = 0.1  
        self.df = 0.95
        self.epsilon = 1
        self.min_epsilon = 0.01
        self.decay_rate = 0.995
        self.total_reward = 0

    def get_state(self, paddle, ball, ball_speed_x, ball_speed_y):
        rel_y = (paddle.centery - ball.centery) // 20
        dir_x = 1 if ball_speed_x > 0 else -1
        return (rel_y, dir_x)

    def choose_action(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(3)
        if random.random() < self.epsilon:
            return random.randint(0, 2)
        return np.argmax(self.q_table[state])

    def learn(self, state, action, reward, next_state):
        self.total_reward += reward
        if next_state not in self.q_table:
            self.q_table[next_state] = np.zeros(3)
        old_val = self.q_table[state][action]
        next_max = np.max(self.q_table[next_state])
        self.q_table[state][action] = old_val + self.lr * (reward + self.df * next_max - old_val)
        
    def update_epsilon(self):
        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.decay_rate

    def save_data(self):
        with open(self.filename, 'wb') as f:
            pickle.dump(self.q_table, f)

    def load_data(self):
        if os.path.exists(self.filename):
            try:
                with open(self.filename, 'rb') as f:
                    data = pickle.load(f)
    
                if isinstance(data, dict):
                    return data
            except Exception as e:
                print(f"Error loading {self.filename}: {e}")
        return {}

def ball_animation():
    global ball_speed_x, ball_speed_y, player_reward, opponent_reward
    ball.x += ball_speed_x
    ball.y += ball_speed_y

    if ball.top <= 0 or ball.bottom >= screen_height:
        ball_speed_y *= -1

    if ball.left <= 0: 
        opponent_reward = -20
        reset_ball()
    if ball.right >= screen_width: 
        player_reward = -20
        reset_ball()

    if ball.colliderect(player):
        ball_speed_y *= -1
        ball_speed_x *= -1.1
        player_reward = 15
    if ball.colliderect(opponent):
        ball_speed_y *= -1
        ball_speed_x *= -1.1
        opponent_reward = 15

def reset_ball():
    global ball_speed_x, ball_speed_y, game_played
    ball.center = (screen_width // 2, screen_height // 2)
    ball_speed_x = 2 * random.choice((1, -1))
    ball_speed_y = 2 * random.choice((1, -1))
    game_played += 1
    
    player_agent.update_epsilon()
    opp_agent.update_epsilon()
    
    player_agent.save_data()
    opp_agent.save_data()

def draw_hud():
    
    p_eps = font.render(f"P-Exploration: {player_agent.epsilon:.2f}", True, (200, 200, 255))
    screen.blit(p_eps, (screen_width - 250, 80))
    o_eps = font.render(f"O-Exploration: {opp_agent.epsilon:.2f}", True, (200, 200, 255))
    screen.blit(o_eps, (20, 80))
    
    game_played_text = font.render(f"Games Played: {game_played}", True,(255, 0, 0))
    p_reward_text = font.render(f"Player Reward: {player_agent.total_reward}", True, (255, 255, 255))
    o_reward_text = font.render(f"Opponent Reward: {opp_agent.total_reward}", True, (255, 255, 255))
    p_knowledge = font.render(f"P-States: {len(player_agent.q_table)}", True, (200, 200, 255))
    o_knowledge = font.render(f"O-States: {len(opp_agent.q_table)}", True, (200, 200, 255))
    
    screen.blit(game_played_text, (screen_width // 2 - 50, 20))
    screen.blit(p_reward_text, (screen_width - 250, 20))
    screen.blit(o_reward_text, (20, 20))
    screen.blit(p_knowledge, (screen_width - 250, 50))
    screen.blit(o_knowledge, (20, 50))

pygame.mixer.pre_init(44100,16,2,512)
pygame.init()
pygame.mixer.init()
font = pygame.font.SysFont("Arial", 24)
clock = pygame.time.Clock()
info = pygame.display.Info()
screen_width = max(info.current_w, info.current_h)
screen_height = min(info.current_w, info.current_h)
screen = pygame.display.set_mode((screen_width, screen_height), pygame.FULLSCREEN | pygame.SCALED)

ball = pygame.Rect(screen_width//2-15, screen_height//2-15, 30, 30)
player = pygame.Rect(screen_width-20, screen_height//2-70, 10, 140)
opponent = pygame.Rect(10, screen_height//2-70, 10, 140)

player_agent = RLAgent("player_q_table.pkl")
opp_agent = RLAgent("opponent_q_table.pkl")
ball_speed_x, ball_speed_y, game_played = 2, 2, 0

while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            player_agent.save_data()
            opp_agent.save_data()
            pygame.quit()
            sys.exit()

    p_state = player_agent.get_state(player, ball, ball_speed_x, ball_speed_y)
    o_state = opp_agent.get_state(opponent, ball, ball_speed_x, ball_speed_y)
    p_action = player_agent.choose_action(p_state)
    o_action = opp_agent.choose_action(o_state)

    if p_action == 0: player.y -= 7
    if p_action == 2: player.y += 7
    if o_action == 0: opponent.y -= 7
    if o_action == 2: opponent.y += 7

    player_reward, opponent_reward = 0, 0 
    ball_animation()
    
    p_next_state = player_agent.get_state(player, ball, ball_speed_x, ball_speed_y)
    o_next_state = opp_agent.get_state(opponent, ball, ball_speed_x, ball_speed_y)
    player_agent.learn(p_state, p_action, player_reward, p_next_state)
    opp_agent.learn(o_state, o_action, opponent_reward, o_next_state)

    player.clamp_ip(screen.get_rect())
    opponent.clamp_ip(screen.get_rect())
    screen.fill((30, 30, 30))
    
    pygame.draw.rect(screen, (200, 200, 200), player)
    pygame.draw.rect(screen, (200, 200, 200), opponent)
    pygame.draw.ellipse(screen, (200, 200, 200), ball)
    
    draw_hud()
    
    pygame.display.flip()
    clock.tick(1060)