
from mesa import Model
from mesa.datacollection import DataCollector
from mesa.discrete_space import CellAgent, OrthogonalVonNeumannGrid
from mesa.discrete_space.property_layer import PropertyLayer

import numpy as np

from sugarscape_map import generate_base_terrain
from sugarscape_map import generate_water
from sugarscape_agents import SugarAgent
from sugarscape_disease import SugarDisease

def flatten(list_of_lists):
    return [item for sublist in list_of_lists for item in sublist]

def geometric_mean(list_of_prices):
    if not list_of_prices:
        return np.nan
    return np.exp(np.log(list_of_prices).mean())

def get_trade(agent):
    if isinstance(agent, SugarAgent):
        return agent.trade_partners
    else:
        return None

def price_spread(list_of_prices):
    if len(list_of_prices) == 0:
        return np.nan
    return np.log(list_of_prices).std()

class Sugarscape(Model):

    def __init__(
            self,
            height = 50,
            width = 50,
            init_pop = 400,
            endowment_min = 25,
            endowment_max = 50,
            metabolism_min = 1,
            metabolism_max = 5,
            vision_min = 1,
            vision_max = 5,
            lifespan_min = 70,
            lifespan_max = 100,
            pollution_decay = .1,
            pollution_factor = 0.05,
            pollution_damage = 0.5,
            is_summer = True,
            season_length = 50,
            winter_factor = 0.5,
            new_disease_chance = .05,
            enable_trade = True,
            enable_fights = True,
            max_fight_take_rate = .5,
            culture_length = 11,
            fertility_thresh = .75,
            rng = None
    ):
        super().__init__(rng = rng)
        self.width = width
        self.height = height
        self.pollution_decay = pollution_decay
        self.pollution_factor = pollution_factor
        self.pollution_damage = pollution_damage
        self.lifespan_min = lifespan_min
        self.lifespan_max = lifespan_max
        self.starvation_deaths = 0
        self.is_summer = is_summer
        self.season_length = season_length
        self.winter_factor = winter_factor
        self.enable_trade = enable_trade
        self.enable_fights = enable_fights
        self.diseases = []
        self.new_disease_chance = new_disease_chance
        self.culture_length = culture_length
        self.max_fight_take_rate = max_fight_take_rate
        self.fight_deaths = []
        self.total_fights = 0
        self.fertility_thresh = fertility_thresh


        self.grid = OrthogonalVonNeumannGrid(
            (self.width, self.height), torus = True   , random = self.random
        )

        self.datacollector = DataCollector(
            model_reporters = {
                "# of Agents": lambda m: len(m.agents),
                "Starvation Deaths": "starvation_deaths",
                "Trade Volume": lambda m: sum(len(a.trade_partners) for a in m.agents),
                "Price": lambda m: geometric_mean(
                    flatten([a.prices for a in m.agents])
                ),
                "Price Spread": lambda m: price_spread(
                    flatten([a.prices for a in m.agents])
                ),
                "Share Culture Red": lambda m: sum(a.color for a in m.agents) / max(1, len(m.agents)),
                "Total Fights": "total_fights",
                "Fight Deaths": lambda m: len(m.fight_deaths)
            },
            agent_reporters = {
                "Trade Network": lambda a: get_trade(a)
            }
        )

        #self.sugar_distribution = np.genfromtxt("sugar-map.txt")
        map_seed = int(self.rng.integers(1_000_000))
        self.sugar_distribution = generate_base_terrain(seed = map_seed) + 1
        self.spice_distribution = generate_base_terrain(seed = map_seed + 250) + 1
        self.water_distribution = generate_water(self.sugar_distribution,
                                                 self.spice_distribution,
                                                 seed = map_seed + 500,
                                                 coverage = .18,
                                                 fertility_pull = .25)
        self.water_distance = self.dist_from_water(self.water_distribution)

        self.grid.add_property_layer(
            PropertyLayer.from_data("sugar", self.sugar_distribution)
        )
        self.grid.add_property_layer(
            PropertyLayer.from_data("spice", self.spice_distribution)
        )
        self.grid.add_property_layer(
            PropertyLayer.from_data("water", self.water_distribution)
        )
        self.grid.add_property_layer(
            PropertyLayer("pollution", (self.width, self.height), default_value = 0.0, dtype = np.float64)
        )

        land = [cell for cell in self.grid.all_cells.cells if not cell.water]

        SugarAgent.create_agents(
            self,
            init_pop,
            self.random.choices(land, k = init_pop),
            endow_sugar = self.rng.integers(
                endowment_min, endowment_max, (init_pop,), endpoint = True
            ),
            endow_spice = self.rng.integers(
                endowment_min, endowment_max, (init_pop,), endpoint = True
            ),
            metabolism_sugar = self.rng.integers(
                metabolism_min, metabolism_max, (init_pop,), endpoint = True
            ),
            metabolism_spice = self.rng.integers(
                metabolism_min, metabolism_max, (init_pop,), endpoint = True
            ),
            vision = self.rng.integers(
                vision_min, vision_max, (init_pop,), endpoint = True
            ),
            sex = self.random.choices(("Male", "Female"), k = init_pop),
            start_age = self.rng.integers(0, lifespan_min, (init_pop,), endpoint = True),
            strength = self.rng.beta(10, 10, (init_pop,)),
            culture_length = self.culture_length,
            lifespan = self.rng.integers(lifespan_min, lifespan_max, (init_pop,), endpoint = True)
        )

    def season_change(self):
        if self.season_length == 0:
            return

        if self.steps % self.season_length == 0:
            self.is_summer = not self.is_summer

    def neighbor_sum(self, a):
        """For each cell, the total of its 4 neighbors, wrapping at the edges."""
        return (np.roll(a, 1, axis=0) + np.roll(a, -1, axis=0)
                + np.roll(a, 1, axis=1) + np.roll(a, -1, axis=1))

    def dist_from_water(self, a):
        distance = np.where(a > 0, 0, np.inf)

        while True:
            nearest_neighbor = np.minimum.reduce([
                np.roll(distance, 1, axis = 0), np.roll(distance, -1, axis = 0),
                np.roll(distance, 1, axis = 1), np.roll(distance, -1, axis = 1)
            ])
            updated = np.minimum(distance, nearest_neighbor + 1)

            if np.array_equal(updated, distance):
                return distance
            distance = updated



    def regrowth(self,
                 resource,
                 baseline = 0.05,
                 self_multi = 0.2,
                 neighbor_multi = 0.1,
                 winter_factor = 0.5,
                 water_factor = 1.5):
        if self.season_length == 0:
            winter_factor = 1

        neighbor_mean = self.neighbor_sum(resource) / 4

        growth = baseline + self_multi * resource + neighbor_multi * neighbor_mean
        growth *= 1 + (water_factor - 1) * 0.5 ** (self.water_distance - 1)

        half = self.height // 2
        if self.is_summer:
            growth[:, :half] *= winter_factor
        else:
            growth[:, half:] *= winter_factor

        return growth

    def new_disease(self):
        if len(self.agents) == 0:
            return

        dna_length = self.rng.integers(6, 15, endpoint = True)
        disease = SugarDisease(
            dna = "".join(self.random.choices("01", k = dna_length)),
            infect_rate = self.rng.beta(3, 7),
            metabolic_penalty = self.rng.choice([1, 2, 3], p = [.8, .18, .02])
        )
        patient_zero = self.random.choice(list(self.agents))
        patient_zero.diseases.append(disease)
        self.diseases.append(disease)

    def step(self):
        sugar = self.grid.sugar.data
        spice = self.grid.spice.data
        pollution = self.grid.pollution.data

        sugar_growth = self.regrowth(sugar, 1, .1, .05, self.winter_factor) * self.pollution_damage ** pollution
        spice_growth = self.regrowth(spice, 1, .1, .05, self.winter_factor) * self.pollution_damage ** pollution

        self.grid.sugar.data[:] = np.minimum(
            sugar + sugar_growth, self.sugar_distribution
        )
        self.grid.spice.data[:] = np.minimum(
            spice + spice_growth, self.spice_distribution
        )
        self.grid.pollution.data[:] = (1 - self.pollution_decay) * pollution

        agent_shuffle = self.agents_by_type[SugarAgent].shuffle()

        for agent in agent_shuffle:
            agent.prices = []
            agent.trade_partners = []
            if agent.cell is None:
                continue
            agent.move()
            if agent.cell is None:
                continue
            agent.eat()
            agent.spread_culture()
            agent.spread_disease()
            agent.maybe_sex()
            agent.maybe_die()

        if self.rng.random() < self.new_disease_chance:
            self.new_disease()

        self.season_change()

        if not self.enable_trade:
            self.datacollector.collect(self)
            return

        agent_shuffle = self.agents_by_type[SugarAgent].shuffle()

        for agent in agent_shuffle:
            agent.trade_with_neighbors()

        self.datacollector.collect(self)
        agent_trades = self.datacollector._agent_records[self.steps]
        agent_trades = [agent for agent in agent_trades if agent[2] is not None]
        self.datacollector._agent_records[self.steps] = agent_trades