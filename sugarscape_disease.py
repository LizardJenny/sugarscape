class SugarDisease:

    def __init__(
            self,
            dna = '1111',
            infect_rate = 0.1,
            metabolic_penalty = 1,
            mutate_rate = 0
    ):
        self.dna = dna
        self.infect_rate = infect_rate
        self.metabolic_penalty = metabolic_penalty
        self.mutate_rate = mutate_rate