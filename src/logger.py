import logging                 # records messages at different levels
import os                      # builds file paths and creates folders
from datetime import datetime  # gives the current date and time

# the project root is the folder above src/, so logs/ always lands in the same place
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)                  # create logs/ if it's missing

# one log file per run, named with the start time
LOG_FILE = os.path.join(LOG_DIR, f"{datetime.now():%Y-%m-%d_%H-%M-%S}.log")

logging.basicConfig(
    level=logging.INFO,                              # record INFO and above (warnings, errors)
    format="%(asctime)s | %(levelname)s | %(module)s:%(lineno)d | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),               # write to the .log file
        logging.StreamHandler(),                     # also print to the terminal
    ],
)

logger = logging.getLogger("campus_recruitment")     # the name shows up in your logs