# --- General Simulation Parameters ---
DT = 1.0  # Timestep in minutes

# --- Thermal Model Constants (Simplified) ---
C_RACK = 500.0  # Heat capacity of an individual rack (J/°C)
C_ROOM = 2000.0  # Heat capacity of the room air (J/°C)
U_RACK_ROOM = 0.1  # Heat transfer coefficient rack <-> room (W/°C)
U_OUT = 0.05  # Heat transfer coefficient room <-> outside (W/°C)

# --- Cooling System Efficiency & Capacity ---
AC_COEFF = 5.0  # Base Cooling Power Multiplier for AC (before COP)
FAN_COEFF = 2.0  # Base Cooling Power Multiplier for Fans

# --- Power Consumption (kW) ---
FAN_POWER_COEFF = 200.0  # Total Fan Power (kW) at max speed (fan_eff=1.0)
AC_BASE_POWER = 500.0  # AC Power Base Load (kW)
AC_VAR_POWER = 1000.0  # AC Max Variable Power (kW)

# --- COP (Coefficient of Performance) Constants ---
COP_MAX = 6.0  # Max realistic COP
COP_MIN = 1.5  # Min realistic COP
# Factor relating COP to the inverse of the temp difference (T_out - T_room)
# Higher value means higher base COP
COP_DELTA_FACTOR = 40.0
COP_HUM_EFFECT = 0.5  # Max COP penalty due to high humidity

# --- Humidity Dynamics Constants ---
TAU_HUM = 60.0  # Time constant for humidity dynamics (in minutes)
HUM_AC_COEFF = -0.005  # AC dehumidification effect per step (negative value)
HUM_NOISE = 0.001  # Small random fluctuation (standard deviation)
HUM_MIN = 0.3  # Min humidity constraint
HUM_MAX = 0.8  # Max humidity constraint

# --- Safety & Reward Parameters ---
T_SAFE_LOW = 18.0  # Minimum desired room temperature (°C)
T_SAFE_HIGH = 27.0  # Maximum safe rack temperature (°C)

# --- Sensor Noise ---
TEMP_SENSOR_NOISE = 0.2  # Standard deviation of temperature sensor noise (°C)
