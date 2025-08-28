import enum

class Solver(enum.Enum):
    CLOSED_FORM = 1
    GRADIENT_DESCENT = 2
    
class GradientDescentParams:
    learning_rate = 0
    n_iterations = 0
    
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations