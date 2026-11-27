# Failure analysis: `outputs/eval/baseline/qwen3-4b`

| outcome | count | share |
|---|---|---|
| wrong_answer | 121 | 84% |
| no_submission | 13 | 9% |
| pass | 8 | 6% |
| format_error | 2 | 1% |

## Wrong answers (121): what happened on the maps

| episode outcome | maps |
|---|---|
| collision | 436 |
| controller_error | 355 |
| timeout | 90 |
| reached | 71 |

## Format errors by rule

| rule | count |
|---|---|
| no top-level | 2 |

Truncated completions (hit max tokens): 13; no_submission among them: 13 of 13.

## Per task outcome mix

| task | pass | wrong | timeout | format | none |
|---|---|---|---|---|---|
| t01_open | 4 | 4 | 0 | 0 | 0 |
| t02_side_obstacles | 4 | 4 | 0 | 0 | 0 |
| t03_small_blocker | 0 | 8 | 0 | 0 | 0 |
| t04_blocker | 0 | 7 | 0 | 0 | 1 |
| t05_sparse | 0 | 8 | 0 | 0 | 0 |
| t06_dense | 0 | 8 | 0 | 0 | 0 |
| t07_wide_gap | 0 | 7 | 0 | 0 | 1 |
| t08_narrow_gap | 0 | 6 | 0 | 0 | 2 |
| t09_u_trap | 0 | 8 | 0 | 0 | 0 |
| t10_double_wall | 0 | 5 | 0 | 2 | 1 |
| t11_limited_sparse | 0 | 7 | 0 | 0 | 1 |
| t12_limited_dense | 0 | 8 | 0 | 0 | 0 |
| t13_limited_u_trap | 0 | 5 | 0 | 0 | 3 |
| t14_low_accel | 0 | 8 | 0 | 0 | 0 |
| t15_tight_time | 0 | 8 | 0 | 0 | 0 |
| t16_diff_open | 0 | 7 | 0 | 0 | 1 |
| t17_diff_dense | 0 | 7 | 0 | 0 | 1 |
| t18_diff_u_trap | 0 | 6 | 0 | 0 | 2 |

## Examples

**format_error** (t10_double_wall #2): no top-level def control(obs)

```
```python
import math
import numpy as np
from typing import Dict, Tuple, List, Optional

class Controller:
    def __init__(self):
        self.last_position = None
        self.last_velocity = None
        self.last_time = 0.0
        self.arena_size = 0.0
        self.robot_radius = 0.0
        self.goal_radius = 0.0
        self.max_speed = 0.0
        self.max_accel = 0.0
        self.sensing_range = None
        self.step = 0
        self.max_steps = 0
    
    def control(self, obs: Dict) -> Tuple[float, float]:
        # Update controller state
        self.arena_size = obs["arena_size"
```

**format_error** (t10_double_wall #5): no top-level def control(obs)

```
```python
import math
import numpy as np
from typing import Dict, Tuple, List, Optional

class Controller:
    def __init__(self):
        self.last_position = None
        self.last_velocity = None
        self.last_time = 0.0
        self.arena_size = 0.0
        self.robot_radius = 0.0
        self.goal_radius = 0.0
        self.max_speed = 0.0
        self.max_accel = 0.0
        self.sensing_range = None
        self.step = 0
        self.max_steps = 0
    
    def control(self, obs: Dict) -> Tuple[float, float]:
        # Update controller parameters
        self.arena_size = obs["arena_
```

**no_submission** (t04_blocker #7): no code found

```
```python
import math
import numpy as np
from collections import deque

def control(obs: dict) -> tuple[float, float]:
    # Extract observation data
    position = np.array(obs["position"])
    velocity = np.array(obs["velocity"])
    goal = np.array(obs["goal"])
    obstacles = obs["obstacles"]
    arena_size = obs["arena_size"]
    robot_radius = obs["robot_radius"]
    goal_radius = obs["goal_radius"]
    max_speed = obs["max_speed"]
    max_accel = obs["max_accel"]
    dt = obs["dt"]
    step = obs["step"]
    max_steps = obs["max_steps"]
    
    # Check if goal is reached
    if np.lina
```

**no_submission** (t07_wide_gap #4): no code found

```
```python
import math
import numpy as np
from collections import deque

def control(obs: dict) -> tuple[float, float]:
    # Extract observations
    position = np.array(obs["position"])
    velocity = np.array(obs["velocity"])
    goal = np.array(obs["goal"])
    obstacles = obs["obstacles"]
    arena_size = obs["arena_size"]
    robot_radius = obs["robot_radius"]
    goal_radius = obs["goal_radius"]
    max_speed = obs["max_speed"]
    max_accel = obs["max_accel"]
    dt = obs["dt"]
    sensing_range = obs["sensing_range"]
    step = obs["step"]
    max_steps = obs["max_steps"]
    
    # Ch
```

**no_submission** (t08_narrow_gap #1): no code found

```
```python
import math
import numpy as np
from collections import deque

def control(obs: dict) -> tuple[float, float]:
    # Extract parameters
    position = np.array(obs["position"])
    velocity = np.array(obs["velocity"])
    goal = np.array(obs["goal"])
    obstacles = obs["obstacles"]
    arena_size = obs["arena_size"]
    robot_radius = obs["robot_radius"]
    goal_radius = obs["goal_radius"]
    max_speed = obs["max_speed"]
    max_accel = obs["max_accel"]
    dt = obs["dt"]
    sensing_range = obs["sensing_range"]
    step = obs["step"]
    max_steps = obs["max_steps"]
    
    # Chec
```
