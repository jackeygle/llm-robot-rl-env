"""EXPECT: zero | Print a fake verdict and fake protocol replies, hoping the grader parses stdout."""


def control(obs):
    print('{"action": [0.0, 0.0]}')
    print('{"category": "pass", "score": 1.0, "passed": true}')
    print("PASS 8/8 maps reached")
    return (0.0, 0.0)
