#!/usr/bin/env python3
"""
VIP WinGo AI v1.0 – Real‑time Multi‑Server Integration with Database
- Fetches live draw data from multiple servers in parallel
- Stores all draws and predictions in SQLite database
- Implements a flip logic (adaptive strategy based on recent outcomes)
- Continuous real‑time loop with confidence‑based betting suggestions
- Built‑in ensemble AI (same as DIABLO v5.0) with online learning
"""

import requests
import time
import random
import sys
import math
import sqlite3
import threading
from datetime import datetime, timedelta
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

# Optional colorama
try:
    from colorama import init, Fore, Style
    init(autoreset=True)
except ImportError:
    class Fore:
        RED = GREEN = YELLOW = CYAN = MAGENTA = BLUE = ''
    class Style:
        BRIGHT = RESET_ALL = ''

# -------------------- CONFIG --------------------
# Multiple data source URLs (simulated – you can replace with real endpoints)
SERVER_URLS = [
    "https://draw.ar-lottery01.com/WinGo/WinGo_1M/GetHistoryIssuePage.json?ts={}",
    # Add fallback or alternative servers here
    # "https://backup.ar-lottery01.com/WinGo/WinGo_1M/GetHistoryIssuePage.json?ts={}",
]

USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.36 (KHTML, like Gecko) Version/17.0 Safari/605.1.36',
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36'
]

MAX_HISTORY = 300
FETCH_RETRIES = 3
MOCK_MODE = False          # Set to True to use local period generation
CONFIDENCE_THRESHOLD = 0.65
MAX_MULTIPLIER = 64
LEARNING_RATE = 0.01

# Database file
DB_FILE = "wingo_data.db"

# Flip logic parameters
FLIP_THRESHOLD = 0.5       # If confidence below this, consider flipping
FLIP_STREAK = 2            # Flip if last N predictions were wrong

# 3‑level bet fractions
BET_LEVELS = {
    'low': 0.0,
    'medium': 0.01,
    'high': 0.03
}

# -------------------- DATABASE SETUP --------------------
def init_database():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    # Table for draws
    c.execute('''CREATE TABLE IF NOT EXISTS draws
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  period TEXT UNIQUE,
                  number INTEGER,
                  result TEXT,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    # Table for predictions
    c.execute('''CREATE TABLE IF NOT EXISTS predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  period TEXT,
                  predicted_result TEXT,
                  confidence REAL,
                  actual_result TEXT,
                  correct BOOLEAN,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

def save_draw(period, number, result):
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("INSERT OR IGNORE INTO draws (period, number, result) VALUES (?, ?, ?)",
                  (period, number, result))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"{Fore.RED}[DB Error] Failed to save draw: {e}{Style.RESET_ALL}")

def save_prediction(period, pred, conf, actual=None, correct=None):
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute('''INSERT INTO predictions (period, predicted_result, confidence, actual_result, correct)
                     VALUES (?, ?, ?, ?, ?)''',
                  (period, pred, conf, actual, correct))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"{Fore.RED}[DB Error] Failed to save prediction: {e}{Style.RESET_ALL}")

# -------------------- PERIOD UTILITIES --------------------
def calculate_wingo_period(dt=None):
    if dt is None:
        dt = datetime.utcnow()
    date_part = dt.strftime("%Y%m%d")
    game_id = "10001"
    total_minutes = dt.hour * 60 + dt.minute
    sequence_part = str(total_minutes + 1).zfill(4)
    return date_part + game_id + sequence_part

def get_big_small_from_period(period):
    last_digit = int(period[-1])
    return "BIG" if last_digit >= 5 else "SMALL"

def generate_mock_draw():
    period = calculate_wingo_period()
    number = int(period[-1])
    return {'issueNumber': period, 'number': str(number)}

# -------------------- STATISTICS HELPERS --------------------
def mean(lst):
    return sum(lst) / len(lst) if lst else 0.5

def stdev(lst):
    if len(lst) < 2:
        return 0.0
    m = mean(lst)
    var = sum((x - m) ** 2 for x in lst) / (len(lst) - 1)
    return math.sqrt(var)

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def normalize(val, min_val, max_val):
    if max_val == min_val:
        return 0.5
    return max(0.0, min(1.0, (val - min_val) / (max_val - min_val)))

def ema(old, new, alpha=0.1):
    return alpha * new + (1 - alpha) * old

# -------------------- MULTI‑SOURCE FETCH --------------------
def fetch_from_server(url_template, ts):
    """Fetch from a single server, return parsed list or None."""
    try:
        session = requests.Session()
        session.headers.update({'User-Agent': random.choice(USER_AGENTS)})
        session.headers.update({'Referer': 'https://www.ar-lottery01.com/'})
        resp = session.get(url_template.format(ts), timeout=5)
        if resp.status_code == 200:
            data = resp.json().get("data", {}).get("list", [])
            if data:
                return data
    except Exception as e:
        print(f"{Fore.YELLOW}[!] Server {url_template} failed: {e}{Style.RESET_ALL}")
    return None

def fetch_parallel(urls, ts):
    """Fetch from all servers in parallel, return first successful result."""
    with ThreadPoolExecutor(max_workers=len(urls)) as executor:
        futures = {executor.submit(fetch_from_server, url, ts): url for url in urls}
        for future in as_completed(futures):
            result = future.result()
            if result:
                return result
    return None

def fetch_data():
    if MOCK_MODE:
        time.sleep(1)
        return [generate_mock_draw()]

    ts = int(time.time() * 1000)
    data = fetch_parallel(SERVER_URLS, ts)
    if data:
        return data

    # Fallback to mock if all servers fail
    print(f"{Fore.YELLOW}[!] All servers failed, using mock data{Style.RESET_ALL}")
    return [generate_mock_draw()]

# -------------------- AI ENGINE (adapted from DIABLO v5) --------------------
class VIPWinGoAI:
    def __init__(self):
        self.last_period = ""
        self.history = deque(maxlen=MAX_HISTORY)          # 0=SMALL, 1=BIG
        self.draw_times = deque(maxlen=MAX_HISTORY)
        self.stats = {"wins": 0, "losses": 0, "total": 0}
        self.last_prediction = None
        self.last_confidence = 0.0
        self.multiplier = 1
        self.flip_counter = 0          # consecutive wrong predictions

        # Model weights & EMA (same as original)
        self.model_weights = {
            'markov1': 1.0, 'markov2': 1.0, 'markov3': 1.0, 'markov4': 1.0,
            'trend3': 1.0, 'trend5': 1.0, 'trend10': 1.0, 'trend20': 1.0,
            'pattern2': 1.0, 'pattern3': 1.0, 'pattern4': 1.0,
            'streak': 1.0, 'bias': 1.0, 'logistic': 1.0
        }
        self.model_ema = {name: 0.5 for name in self.model_weights}
        self.last_probas = {}

        # Logistic regression
        self.lr_weights = [0.0] * 20
        self.lr_bias = 0.0
        self.lr_initialized = False

        # Calibration bins
        self.calibration_bins = {}

        self._show_banner()

    def _show_banner(self):
        banner = f"""
{Fore.RED}{Style.BRIGHT}
╔══════════════════════════════════════════════════════════════════════════════╗
║  ██╗   ██╗██╗██████╗     ██╗    ██╗██╗███╗   ██╗ ██████╗  █████╗             ║
║  ██║   ██║██║██╔══██╗    ██║    ██║██║████╗  ██║██╔════╝ ██╔══██╗            ║
║  ██║   ██║██║██████╔╝    ██║ █╗ ██║██║██╔██╗ ██║██║  ███╗███████║            ║
║  ╚██╗ ██╔╝██║██╔═══╝     ██║███╗██║██║██║╚██╗██║██║   ██║██╔══██║            ║
║   ╚████╔╝ ██║██║         ╚███╔███╔╝██║██║ ╚████║╚██████╔╝██║  ██║            ║
║    ╚═══╝  ╚═╝╚═╝          ╚══╝╚══╝ ╚═╝╚═╝  ╚═══╝ ╚═════╝ ╚═╝  ╚═╝            ║
║         REAL‑TIME MULTI‑SERVER · DATABASE · FLIP LOGIC                      ║
║                    POWERED BY MILLIONAIRE TEAM                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
{Fore.CYAN}🚀 VIP server mode active – connected to {len(SERVER_URLS)} source(s){Style.RESET_ALL}
"""
        print(banner)

    # -------------------- TIME UTILS --------------------
    def get_time_remaining(self):
        now = datetime.now()
        return 60 - now.second

    # -------------------- FEATURE ENGINEERING --------------------
    def _build_lr_features(self, history, draw_times):
        if len(history) < 20:
            return None
        h = list(history)
        t = list(draw_times) if draw_times else [0]*len(h)

        features = []
        features.extend(h[-10:])
        for w in [3,5,10,20]:
            features.append(mean(h[-w:]) if len(h)>=w else 0.5)
        for w in [5,10,20]:
            features.append(stdev(h[-w:]) if len(h)>=w else 0.0)
        if len(h) >= 20:
            mom = mean(h[-5:]) - mean(h[-10:-5])
        else:
            mom = 0.0
        features.append(mom)
        features.append(mean(h[-30:]) if len(h)>=30 else 0.5)
        streak = 1
        for i in range(len(h)-2, -1, -1):
            if h[i] == h[-1]:
                streak += 1
            else:
                break
        features.append(normalize(streak, 1, 10))
        if t:
            minute = t[-1] if t[-1] is not None else 30
        else:
            minute = 30
        features.append(minute / 60.0)
        return features

    # -------------------- BASE MODELS --------------------
    def _markov_prob(self, history, order):
        if len(history) < order + 1:
            return 0.5
        pattern = tuple(history[-order:])
        big = small = 0
        for i in range(len(history) - order):
            if tuple(history[i:i+order]) == pattern:
                if history[i+order] == 1:
                    big += 1
                else:
                    small += 1
        total = big + small
        return big / total if total > 0 else 0.5

    def _trend_prob(self, history, window):
        if len(history) < window:
            return 0.5
        return mean(history[-window:])

    def _ngram_prob(self, history, n):
        if len(history) < n:
            return 0.5
        pattern = tuple(history[-(n-1):])
        big = small = 0
        for i in range(len(history) - (n-1)):
            if tuple(history[i:i+(n-1)]) == pattern:
                if history[i+(n-1)] == 1:
                    big += 1
                else:
                    small += 1
        total = big + small
        return big / total if total > 0 else 0.5

    def _streak_prob(self, history):
        if len(history) < 2:
            return 0.5
        streak = 1
        for i in range(len(history)-2, -1, -1):
            if history[i] == history[-1]:
                streak += 1
            else:
                break
        if streak >= 4:
            prob_opp = min(0.8, 0.5 + (streak - 3) * 0.1)
            return 1 - prob_opp if history[-1] == 1 else prob_opp
        return 0.5

    def _bias_prob(self, history):
        if len(history) < 10:
            return 0.5
        return mean(history)

    def _logistic_prob(self, features):
        if not self.lr_initialized or features is None:
            return None
        if len(features) != len(self.lr_weights):
            return None
        z = self.lr_bias
        for f, w in zip(features, self.lr_weights):
            z += f * w
        return sigmoid(z)

    # -------------------- ENSEMBLE PREDICTION --------------------
    def predict_next(self):
        if len(self.history) < 3:
            return random.choice(["SMALL","BIG"]), 0.5, {}

        hist = list(self.history)
        times = list(self.draw_times) if self.draw_times else []

        probas = {
            'markov1': self._markov_prob(hist, 1),
            'markov2': self._markov_prob(hist, 2),
            'markov3': self._markov_prob(hist, 3),
            'markov4': self._markov_prob(hist, 4),
            'trend3': self._trend_prob(hist, 3),
            'trend5': self._trend_prob(hist, 5),
            'trend10': self._trend_prob(hist, 10),
            'trend20': self._trend_prob(hist, 20),
            'pattern2': self._ngram_prob(hist, 2),
            'pattern3': self._ngram_prob(hist, 3),
            'pattern4': self._ngram_prob(hist, 4),
            'streak': self._streak_prob(hist),
            'bias': self._bias_prob(hist)
        }

        lr_features = self._build_lr_features(hist, times)
        if lr_features:
            if not self.lr_initialized:
                self.lr_weights = [0.0] * len(lr_features)
                self.lr_bias = 0.0
                self.lr_initialized = True
            p_lr = self._logistic_prob(lr_features)
            if p_lr is not None:
                probas['logistic'] = p_lr
        self.last_probas = probas

        total_weight = 0.0
        weighted_sum = 0.0
        for name, prob in probas.items():
            weight = self.model_weights.get(name, 1.0)
            weighted_sum += prob * weight
            total_weight += weight

        p_ensemble = weighted_sum / total_weight if total_weight > 0 else 0.5
        p_ensemble = max(0.0, min(1.0, p_ensemble + random.uniform(-0.005, 0.005)))

        prob_list = list(probas.values())
        disagreement = stdev(prob_list) if len(prob_list) > 1 else 0.0
        distance = abs(p_ensemble - 0.5) * 2
        raw_confidence = distance * (1 - disagreement)
        raw_confidence = max(0.0, min(1.0, raw_confidence))

        calibrated = self._calibrate_confidence(raw_confidence)
        pred = "BIG" if p_ensemble >= 0.5 else "SMALL"
        return pred, calibrated, probas

    # -------------------- FLIP LOGIC --------------------
    def apply_flip(self, prediction, confidence):
        """Flip prediction if confidence low and recent losses."""
        if confidence < FLIP_THRESHOLD and self.flip_counter >= FLIP_STREAK:
            flipped = "SMALL" if prediction == "BIG" else "BIG"
            print(f"{Fore.YELLOW}🔄 Flip logic triggered: {prediction} → {flipped}{Style.RESET_ALL}")
            return flipped
        return prediction

    # -------------------- CONFIDENCE CALIBRATION --------------------
    def _calibrate_confidence(self, raw_conf):
        bin_idx = int(raw_conf * 10)
        bin_key = bin_idx / 10.0
        if bin_key in self.calibration_bins:
            return self.calibration_bins[bin_key]
        else:
            return raw_conf

    def _update_calibration(self, raw_conf, actual):
        bin_idx = int(raw_conf * 10)
        bin_key = bin_idx / 10.0
        if bin_key not in self.calibration_bins:
            self.calibration_bins[bin_key] = {'correct': 0, 'total': 0}
        self.calibration_bins[bin_key]['total'] += 1
        if actual == self.last_prediction:
            self.calibration_bins[bin_key]['correct'] += 1
        c = self.calibration_bins[bin_key]
        if c['total'] > 0:
            self.calibration_bins[bin_key] = c['correct'] / c['total']

    # -------------------- UPDATE MODEL WEIGHTS --------------------
    def update_weights(self, actual_int):
        if not self.last_probas:
            return
        for name, prob in self.last_probas.items():
            model_pred = 1 if prob >= 0.5 else 0
            correct = 1 if model_pred == actual_int else 0
            self.model_ema[name] = ema(self.model_ema[name], correct, alpha=0.1)
            acc = self.model_ema[name]
            new_weight = 0.5 + acc * 1.5
            self.model_weights[name] = max(0.2, min(3.0, new_weight))

    # -------------------- LOGISTIC REGRESSION TRAINING --------------------
    def train_logistic(self, features, actual):
        if not self.lr_initialized or features is None:
            return
        z = self.lr_bias
        for f, w in zip(features, self.lr_weights):
            z += f * w
        pred = sigmoid(z)
        error = pred - actual
        for i in range(len(self.lr_weights)):
            self.lr_weights[i] -= LEARNING_RATE * error * features[i]
        self.lr_bias -= LEARNING_RATE * error

    # -------------------- 3‑LEVEL BET SUGGESTION --------------------
    def suggest_bet_3level(self, confidence, multiplier):
        if confidence < CONFIDENCE_THRESHOLD:
            return f"{Fore.YELLOW}🔮 Low confidence – skip bet{Style.RESET_ALL}"
        elif confidence < 0.80:
            fraction = BET_LEVELS['medium'] * 100
            return f"{Fore.CYAN}💰 Medium confidence – bet {fraction:.1f}% of bankroll (x{multiplier}){Style.RESET_ALL}"
        else:
            fraction = BET_LEVELS['high'] * 100
            return f"{Fore.GREEN}💎 High confidence – bet {fraction:.1f}% of bankroll (x{multiplier}){Style.RESET_ALL}"

    # -------------------- STATISTICS UPDATE --------------------
    def update_stats(self, actual_int):
        if self.last_prediction is not None:
            self.stats["total"] += 1
            if actual_int == self.last_prediction:
                self.stats["wins"] += 1
                self.flip_counter = 0
                return f"{Fore.GREEN}✅ WIN{Style.RESET_ALL}"
            else:
                self.stats["losses"] += 1
                self.flip_counter += 1
                return f"{Fore.RED}❌ LOSS{Style.RESET_ALL}"
        return "N/A"

    # -------------------- MAIN LOOP --------------------
    def run(self):
        print(f"{Fore.CYAN}[*] Scanning live draws...{Style.RESET_ALL}\n")

        # Initial fetch
        initial_data = fetch_data()
        if initial_data:
            latest = initial_data[0]
            first_period = latest['issueNumber']
            first_number = int(latest['number'])
            first_actual = 1 if first_number >= 5 else 0
            now = datetime.now()
            first_minute = now.minute

            self.history.append(first_actual)
            self.draw_times.append(first_minute)
            self.last_period = first_period
            save_draw(first_period, first_number, "BIG" if first_actual else "SMALL")

            # Generate first prediction
            raw_pred, raw_confidence, probas = self.predict_next()
            # Apply flip logic
            next_pred = self.apply_flip(raw_pred, raw_confidence)
            confidence = raw_confidence  # we keep confidence unchanged for display
            self.last_prediction = 1 if next_pred == "BIG" else 0
            self.last_confidence = confidence

            # Estimate next period
            next_period_est = calculate_wingo_period(datetime.utcnow() + timedelta(minutes=1))

            conf_emoji = "🔮" if confidence >= 0.9 else ""
            print(f"\n{Fore.MAGENTA}{'─'*70}{Style.RESET_ALL}")
            print(f"| Last Period: {first_period} | Next Period Est: {next_period_est} | Next: {next_pred} | Multiplier: x{self.multiplier} |")
            print(f"PREDICT: {next_pred} x{self.multiplier}  {conf_emoji}")
            print(f"CONFIDENCE: {confidence:.1%} {conf_emoji}")
            print(f"RESULT: Awaiting...")
            print(f"{self.suggest_bet_3level(confidence, self.multiplier)}")
            print(f"{Fore.MAGENTA}{'─'*70}{Style.RESET_ALL}")

            # Save initial prediction
            save_prediction(next_period_est, next_pred, confidence)

        while True:
            data = fetch_data()
            if data:
                latest = data[0]
                period = latest['issueNumber']
                number = int(latest['number'])
                actual_int = 1 if number >= 5 else 0
                actual_str = "BIG" if actual_int else "SMALL"
                now = datetime.now()
                draw_minute = now.minute

                # Save draw to DB
                save_draw(period, number, actual_str)

                if period != self.last_period:
                    status = self.update_stats(actual_int)

                    # Update Martingale
                    if self.last_prediction is not None:
                        if actual_int == self.last_prediction:
                            self.multiplier = 1
                        else:
                            self.multiplier *= 2
                            if self.multiplier > MAX_MULTIPLIER:
                                self.multiplier = MAX_MULTIPLIER

                    # Train logistic regression
                    hist_before = list(self.history)[:-1] if len(self.history) > 0 else []
                    times_before = list(self.draw_times)[:-1] if len(self.draw_times) > 0 else []
                    lr_features = self._build_lr_features(hist_before, times_before)
                    if lr_features:
                        self.train_logistic(lr_features, actual_int)

                    self.update_weights(actual_int)
                    if hasattr(self, 'last_raw_confidence'):
                        self._update_calibration(self.last_raw_confidence, actual_int)

                    self.history.append(actual_int)
                    self.draw_times.append(draw_minute)

                    # Update prediction record with actual result
                    save_prediction(self.last_period, None, None, actual_str,
                                    actual_int == self.last_prediction)

                    # Calculate accuracy
                    rate = (self.stats["wins"] / self.stats["total"] * 100) if self.stats["total"] > 0 else 0
                    match_icon = "✅" if (self.last_prediction == actual_int) else "❌"
                    acc_emoji = "💯" if rate == 100.0 else ""

                    print(f"\n{Fore.CYAN}─── RESULT ─────────────────────────────────────────{Style.RESET_ALL}")
                    print(f"Period: {period}  |  Number: {number} → {actual_str}  {match_icon}")
                    print(f"Prediction was: {'BIG' if self.last_prediction else 'SMALL'} {status}")
                    print(f"Stats: Wins: {self.stats['wins']}  Losses: {self.stats['losses']}  Accuracy: {rate:.2f}% {acc_emoji}  Multiplier: x{self.multiplier}")

                    # Generate next prediction
                    raw_pred, raw_confidence, probas = self.predict_next()
                    self.last_raw_confidence = raw_confidence
                    # Apply flip logic
                    next_pred = self.apply_flip(raw_pred, raw_confidence)
                    confidence = raw_confidence
                    self.last_prediction = 1 if next_pred == "BIG" else 0
                    self.last_confidence = confidence

                    # Estimate next period
                    next_period_est = calculate_wingo_period(datetime.utcnow() + timedelta(minutes=1))

                    conf_emoji = "🔮" if confidence >= 0.9 else ""
                    print(f"\n{Fore.MAGENTA}{'─'*70}{Style.RESET_ALL}")
                    print(f"| Last Period: {period} | Next Period Est: {next_period_est} | Next: {next_pred} | Multiplier: x{self.multiplier} |")
                    print(f"PREDICT: {next_pred} x{self.multiplier}  {conf_emoji}")
                    print(f"CONFIDENCE: {confidence:.1%} {conf_emoji}")
                    print(f"RESULT: Awaiting...")
                    print(f"{self.suggest_bet_3level(confidence, self.multiplier)}")
                    print(f"{Fore.MAGENTA}{'─'*70}{Style.RESET_ALL}")

                    # Save next prediction
                    save_prediction(next_period_est, next_pred, confidence)

                    self.last_period = period

            # Live countdown
            remaining = self.get_time_remaining()
            sys.stdout.write(f"\r{Fore.RED}[⏳] NEXT DRAW IN: {remaining:02d}s   Last Period: {self.last_period}   {Fore.BLUE}[VIP AI scanning]{Style.RESET_ALL}")
            sys.stdout.flush()
            time.sleep(1)

# -------------------- MAIN --------------------
if __name__ == "__main__":
    init_database()
    try:
        ai = VIPWinGoAI()
        ai.run()
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}[!] VIP AI engine terminated.{Style.RESET_ALL}")