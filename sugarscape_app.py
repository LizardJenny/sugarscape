from mesa.visualization import Slider, SolaraViz, SpaceRenderer, make_plot_component
from mesa.visualization.components import AgentPortrayalStyle, PropertyLayerStyle

from sugarscape_model import Sugarscape

import warnings

warnings.filterwarnings(
    "ignore",
    message="the convert_dtype parameter is deprecated",
    category=FutureWarning
)

def agent_portrayal(agent):
    return AgentPortrayalStyle(
        x = agent.cell.coordinate[0],
        y = agent.cell.coordinate[1],
        color = 'red' if agent.color else 'purple',
        marker = 'o',
        size = 5,
        zorder = 1
    )

def propertylayer_portrayal(layer):
    if layer.name == 'sugar':
        return PropertyLayerStyle(
            color = 'orange', alpha = 0.8, colorbar = True, vmin = 0, vmax = 10
        )
    elif layer.name == 'water':
        return PropertyLayerStyle(
            color = 'blue', alpha = 1, vmin = 0, vmax = 1
        )
    elif layer.name == 'spice':
        return PropertyLayerStyle(
            color = 'green', alpha = 0.8, colorbar = True, vmin = 0, vmax = 10
        )
    elif layer.name == 'pollution':
        return PropertyLayerStyle(
            color = 'black', alpha = 0.8, colorbar = True, vmin = 0, vmax = 4
        )
    return PropertyLayerStyle(color = 'red', alpha = 0.8, colorbar = True, vmin = 0, vmax = 10)

def post_process(chart):
    chart = chart.properties(width = 500, height = 300)
    return chart

model_params = {
    "rng": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    # Population parameters
    "init_pop": Slider(
        "Initial Population", value=400, min=50, max=500, step=10
    ),
    "enable_trade": {"type": "Checkbox", "value": True, "label": "Enable Trading"},
    "enable_fights": {"type": "Checkbox", "value": True, "label": "Enable Fights"},
    "pollution_factor": Slider("Pollution from Eating Sugar", value = 0.05, min = 0, max = .5, step = 0.05),
    "pollution_decay": Slider("% Pollution Decays per Turn", value = .1, min = 0, max = 1, step = 0.05),
    "pollution_damage": Slider("Pollution Damage to Regrowth", value = .5, min = 0, max = 1, step = 0.1),
    # Agent endowment parameters
    "endowment_min": Slider("Min Initial Endowment", value=25, min=5, max=30, step=1),
    "endowment_max": Slider("Max Initial Endowment", value=50, min=30, max=100, step=1),
    # Metabolism parameters
    "metabolism_min": Slider("Min Metabolism", value=1, min=1, max=3, step=1),
    "metabolism_max": Slider("Max Metabolism", value=5, min=3, max=8, step=1),
    # Vision parameters
    "vision_min": Slider("Min Vision", value=1, min=1, max=3, step=1),
    "vision_max": Slider("Max Vision", value=5, min=3, max=8, step=1),
    # Lifespan parameters
    "lifespan_min": Slider("Min Lifespan", value = 70, min = 40, max = 70, step = 1),
    "lifespan_max": Slider("Max Lifespan", value = 100, min = 70, max = 120, step = 1),
    # Seasonal Parameters
    "season_length": Slider("Season Length", value = 50, min = 0, max = 100, step = 1),
    "winter_factor": Slider("Winter Regrowth Rate", value = 0.5, min = 0, max = 1, step = .05)
}

model = Sugarscape(rng = 50)

renderer = (
    SpaceRenderer(model, backend = 'altair')
    .setup_agents(agent_portrayal)
    .setup_propertylayer(propertylayer_portrayal)
)

renderer.draw_agents()
renderer.draw_propertylayer()

renderer.post_process = post_process

page = SolaraViz(
    model,
    renderer,
    components = [
        make_plot_component("Price Spread", page = 1),
        make_plot_component("# of Agents", page = 1),
        make_plot_component("Price", page = 1),
        make_plot_component("Share Culture Red", page = 1),
        make_plot_component("Total Fights", page = 2),
        make_plot_component("Fight Deaths", page = 2)
    ],
    model_params = model_params,
    name = 'Sugarscape Testing Grounds',
    play_interval = 150
)

page