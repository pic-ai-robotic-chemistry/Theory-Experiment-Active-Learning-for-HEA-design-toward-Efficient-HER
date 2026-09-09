
class PerformancePredictorBase(object):

    def __init__(self, model, desc: str):
        self.model = model
        self.desc = desc

    @abs
    def predict(self, data):
        pass

    @abs
    def train(self, data):
        pass

    @abs
    def evaluate(self, data):
        pass
