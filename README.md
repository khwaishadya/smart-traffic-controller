# Smart ML-Based Traffic Control System

An intelligent traffic simulation built with Python and Pygame that uses ML logic to optimize signal timings.

### Key Features:
* **ML Prediction:** Dynamically calculates green light duration based on vehicle density.
* **4s Gap Logic:** Automatically switches lights if a 4-second gap is detected (Efficiency).
* **Fairness (Round Robin):** Ensures every lane gets a turn (No starvation).
* **Live Dashboard:** Real-time metrics and countdown timers.

### How to Run:
1. Install Pygame: `pip install pygame`
2. Run the script: `python traffic_system.py`
