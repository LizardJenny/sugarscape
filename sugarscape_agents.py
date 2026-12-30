
from mesa.discrete_space import CellAgent
from numpy.lib.stride_tricks import sliding_window_view

import math

def get_distance(cell_1, cell_2, width = 50, height = 50):

    x1, y1 = cell_1.coordinate
    x2, y2 = cell_2.coordinate
    dx = abs(x1 - x2)
    dy = abs(y1 - y2)
    dx = min(dx, width - dx)
    dy = min(dy, height - dy)
    return math.sqrt(dx**2 + dy**2)

def find_closest_substring(str_1, str_2):
    l = len(str_2)
    min_dist = l + 1
    best_idx = -1
    best_sub = ""

    for i in range(len(str_1) - l + 1):
        sub = str_1[i : i + l]

        dist = sum(c1 != c2 for c1, c2 in zip(sub, str_2))

        if dist < min_dist:
            min_dist = dist
            best_idx = i
            best_sub = sub

            if min_dist == 0:
                break

    return best_idx, best_sub, min_dist

class SugarAgent(CellAgent):

    def __init__(
            self,
            model,
            cell,
            endow_sugar = 0,
            endow_spice = 0,
            metabolism_sugar = 0,
            metabolism_spice = 0,
            vision = 0,
            sex = "Male",
            start_age = 0,
            lifespan = 100
    ):
        super().__init__(model)
        self.cell = cell
        self.endow_sugar = endow_sugar
        self.sugar = endow_sugar
        self.endow_spice = endow_spice
        self.spice = endow_spice
        self.metabolism_sugar = metabolism_sugar
        self.metabolism_spice = metabolism_spice
        self.vision = vision
        self.sex = sex
        self.age = start_age
        self.children = []
        self.parents = []
        self.prices = []
        self.trade_partners = []
        self.diseases = []
        self.immune_system = "".join(self.random.choices("01", k = 50))
        self.lifespan = lifespan
        self.starved = 0

    def is_starved(self):
        return (self.sugar <= 0) or (self.spice <= 0)

    def calculate_welfare(self, sugar, spice):
        m_total = self.metabolism_sugar + self.metabolism_spice
        return sugar ** (self.metabolism_sugar / m_total) * spice ** (
            self.metabolism_spice / m_total
        )

    def calculate_MRS(self, sugar, spice):
        return (spice / self.metabolism_spice) / (sugar / self.metabolism_sugar)

    def calculate_sell_spice_amount(self, price):
        if price >= 1:
            sugar = 1
            spice = int(price)
        else:
            sugar = int(1 / price)
            spice = 1
        return sugar, spice

    def sell_spice(self, other, sugar, spice):
        self.sugar += sugar
        other.sugar -= sugar
        self.spice -= spice
        other.spice += spice

    def maybe_sell_spice(self, other, price, welfare_self, welfare_other):

        sugar_exchanged, spice_exchanged = self.calculate_sell_spice_amount(price)

        self_sugar = self.sugar + sugar_exchanged
        other_sugar = other.sugar - sugar_exchanged
        self_spice = self.spice - spice_exchanged
        other_spice = other.spice + spice_exchanged

        if(
            (self_sugar <= 0)
            or (other_sugar <= 0)
            or (self_spice <= 0)
            or (other_spice <= 0)
        ):
            return False

        both_agents_better_off = (
            welfare_self < self.calculate_welfare(self_sugar, self_spice)
        ) and (welfare_other < other.calculate_welfare(other_sugar, other_spice))

        mrs_not_crossing = self.calculate_MRS(
            self_sugar, self_spice
        ) >= other.calculate_MRS(other_sugar, other_spice)

        if not (both_agents_better_off and mrs_not_crossing):
            return False

        self.sell_spice(other, sugar_exchanged, spice_exchanged)

        return True

    def trade(self, other):

        assert self.sugar > 0
        assert self.spice > 0
        assert other.sugar > 0
        assert other.spice > 0

        mrs_self = self.calculate_MRS(self.sugar, self.spice)
        mrs_other = other.calculate_MRS(other.sugar, other.spice)

        welfare_self = self.calculate_welfare(self.sugar, self.spice)
        welfare_other = other.calculate_welfare(other.sugar, other.spice)

        if math.isclose(mrs_self, mrs_other):
            return

        price = math.sqrt(mrs_self * mrs_other)

        if mrs_self > mrs_other:
            sold = self.maybe_sell_spice(other, price, welfare_self, welfare_other)

            if not sold:
                return
        else:
            sold = other.maybe_sell_spice(self, price, welfare_other, welfare_self)

            if not sold:
                return

        self.prices.append(price)
        self.trade_partners.append(other.unique_id)

        self.trade(other)

    def move(self):
        neighboring_cells = [
            cell
            for cell in self.cell.get_neighborhood(self.vision, include_center = True)
            if cell.is_empty or cell is self.cell
        ]

        welfares = [
            self.calculate_welfare(
                self.sugar + cell.sugar,
                self.spice + cell.spice
            )
            for cell in neighboring_cells
        ]

        max_welfare = max(welfares)

        candidates = [
            cell
            for cell, welfare in zip(neighboring_cells, welfares) if math.isclose(welfare, max_welfare)
        ]

        min_dist = min(get_distance(self.cell, cell) for cell in candidates)

        final_candidates = [
            cell
            for cell in candidates
            if math.isclose(get_distance(self.cell, cell), min_dist, rel_tol=1e-02)
        ]

        self.cell = self.random.choice(final_candidates)
        self.age += 1

    def is_fertile(self):
        return ((self.sugar >= self.endow_sugar)
                and (self.spice >= self.endow_spice)
                and (self.age >= 18)
                and (self.age <= 60))

    def eat(self):
        self.sugar += self.cell.sugar
        self.spice += self.cell.spice
        self.cell.pollution += (self.model.pollution_factor * self.cell.sugar)
        self.cell.sugar = 0
        self.cell.spice = 0

        if not self.diseases:
            self.sugar -= self.metabolism_sugar
            self.spice -= self.metabolism_spice
        else:
            total_penalty = 0
            for disease in list(self.diseases):
                total_penalty += disease.metabolic_penalty
                if self.immune_response(disease):
                    self.diseases.remove(disease)

            self.sugar -= (self.metabolism_sugar + total_penalty)
            self.spice -= (self.metabolism_spice + total_penalty)

    def immune_response(self, disease):
        idx, sub, dist = find_closest_substring(self.immune_system, disease.dna)

        if dist == 0:
            return True

        immune_list = list(self.immune_system)
        for offset in range(len(disease.dna)):
            if sub[offset] != disease.dna[offset]:
                immune_list[idx + offset] = disease.dna[offset]
                break

        self.immune_system = "".join(immune_list)
        return False

    def spread_disease(self):
        if not self.diseases:
            return

        neighborhood = self.cell.get_neighborhood(1, include_center = True)
        neighbors = neighborhood.agents

        for disease in list(self.diseases):
            for neighbor in neighbors:
                if disease in neighbor.diseases:
                    continue

                transmission = self.rng.uniform(0,1)

                if (transmission <= disease.infect_rate)\
                        and (find_closest_substring(neighbor.immune_system, disease.dna)[2] > 0):
                    neighbor.diseases.append(disease)

    def maybe_sex(self):
        if self.sex != 'Female' or not self.is_fertile():
            return

        neighborhood = self.cell.get_neighborhood(radius = 1)

        candidate_locations = [cell for cell in neighborhood if cell.is_empty]
        candidate_partners = [
            a for a in neighborhood.agents
            if a.sex != self.sex and a.is_fertile()
        ]

        if not candidate_locations or not candidate_partners:
            return

        partner = self.random.choice(candidate_partners)
        birth_pos = self.random.choice(candidate_locations)

        self_sugar_share = self.endow_sugar/2
        self_spice_share = self.endow_spice/2
        partner_sugar_share = partner.endow_sugar/2
        partner_spice_share = partner.endow_spice/2
        self.sugar -= self_sugar_share
        self.spice -= self_spice_share
        partner.sugar -= partner_sugar_share
        partner.spice -= partner_spice_share
        age_noise = self.rng.integers(-3, 3, endpoint = True)
        low_lifespan = min(self.lifespan, partner.lifespan)
        high_lifespan = max(self.lifespan, partner.lifespan)
        child_lifespan = self.rng.integers(low_lifespan, high_lifespan, endpoint=True)
        child_lifespan += age_noise
        child_lifespan = max(self.model.lifespan_min, min(child_lifespan, self.model.lifespan_max))

        child = self.__class__(
            self.model,
            birth_pos,
            self_sugar_share + partner_sugar_share,
            self_spice_share + partner_spice_share,
            self.random.choice((self.metabolism_sugar, partner.metabolism_sugar)),
            self.random.choice((self.metabolism_spice, partner.metabolism_spice)),
            self.random.choice((self.vision, partner.vision)),
            self.random.choice((self.sex, partner.sex)),
            0,
            child_lifespan
        )

        self.children.append(child)
        partner.children.append(child)
        child.parents.append(self)
        child.parents.append(partner)

    def bequeath(self):
        heirs = [child for child in self.children if child.cell is not None]

        if not heirs:
            return

        sugar_inheritance = int(max(self.sugar/len(heirs), 0))
        spice_inheritance = int(max(self.spice/len(heirs), 0))

        for agent in heirs:
            agent.sugar += sugar_inheritance
            agent.spice += spice_inheritance

    def maybe_die(self):
        starved = self.is_starved()

        if starved or self.age >= self.lifespan:
            if starved:
                self.model.starvation_deaths += 1
            self.bequeath()
            self.remove()

    def trade_with_neighbors(self):
        for a in self.cell.get_neighborhood(radius = self.vision).agents:
            self.trade(a)