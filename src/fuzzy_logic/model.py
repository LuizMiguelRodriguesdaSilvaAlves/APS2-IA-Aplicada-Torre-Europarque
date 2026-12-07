"""Mamdani and zero-order Sugeno fuzzy logic controllers.

Temperature and humidity are the system inputs; the output is an illustrative
additive rate. The membership functions and rules are demonstrations and
must not be interpreted as dosage instructions for a real construction site.
"""
from __future__ import annotations

import numpy as np


def _libraries():
    """Import scikit-fuzzy on demand and provide a clear installation error."""
    try:
        import skfuzzy as fuzz
        from skfuzzy import control
    except ImportError as exc:
        raise RuntimeError("Install the dependencies from requirements.txt.") from exc
    return fuzz, control


def build_mamdani_system():
    """Build the Mamdani system with universes, fuzzy sets, and rules."""
    fuzz, control = _libraries()
    temperature = control.Antecedent(np.arange(0, 51, 1), "temperature")
    humidity = control.Antecedent(np.arange(0, 101, 1), "humidity")
    additive = control.Consequent(np.arange(0, 101, 1), "additive")
    additive.defuzzify_method = "centroid"

    temperature["low"] = fuzz.trimf(temperature.universe, [0, 0, 25])
    temperature["medium"] = fuzz.trimf(temperature.universe, [15, 27, 39])
    temperature["high"] = fuzz.trimf(temperature.universe, [30, 50, 50])

    humidity["low"] = fuzz.trimf(humidity.universe, [0, 0, 45])
    humidity["medium"] = fuzz.trimf(humidity.universe, [25, 50, 75])
    humidity["high"] = fuzz.trimf(humidity.universe, [55, 100, 100])

    additive["low"] = fuzz.trimf(additive.universe, [0, 0, 45])
    additive["medium"] = fuzz.trimf(additive.universe, [25, 50, 75])
    additive["high"] = fuzz.trimf(additive.universe, [55, 100, 100])

    rules = [
        control.Rule(temperature["high"] & humidity["low"], additive["high"]),
        control.Rule(temperature["high"] & humidity["medium"], additive["medium"]),
        control.Rule(temperature["medium"] & humidity["low"], additive["medium"]),
        control.Rule(
            temperature["low"]
            | humidity["high"]
            | (temperature["medium"] & humidity["medium"]),
            additive["low"],
        ),
    ]
    return control.ControlSystem(rules)


def _fuzzy_memberships(temperature_c, humidity_percent):
    """Calculate input membership degrees for the defined fuzzy sets."""
    fuzz, _ = _libraries()
    temperature_degrees = {
        "low": float(fuzz.trimf(np.asarray([temperature_c]), [0, 0, 25])[0]),
        "medium": float(fuzz.trimf(np.asarray([temperature_c]), [15, 27, 39])[0]),
        "high": float(fuzz.trimf(np.asarray([temperature_c]), [30, 50, 50])[0]),
    }
    humidity_degrees = {
        "low": float(fuzz.trimf(np.asarray([humidity_percent]), [0, 0, 45])[0]),
        "medium": float(fuzz.trimf(np.asarray([humidity_percent]), [25, 50, 75])[0]),
        "high": float(fuzz.trimf(np.asarray([humidity_percent]), [55, 100, 100])[0]),
    }
    return temperature_degrees, humidity_degrees


def calculate_sugeno(temperature_c, humidity_percent):
    """Calculate zero-order Sugeno output through a weighted average.

    Each rule has a constant consequent. Rule activation uses minimum/maximum
    operators and is used as the weight in the final result.
    """
    if not (0 <= temperature_c <= 50 and 0 <= humidity_percent <= 100):
        raise ValueError("Temperature or humidity is outside its universe of discourse.")

    temperature, humidity = _fuzzy_memberships(
        temperature_c,
        humidity_percent,
    )
    activations = [
        min(temperature["high"], humidity["low"]),
        min(temperature["high"], humidity["medium"]),
        min(temperature["medium"], humidity["low"]),
        max(
            temperature["low"],
            humidity["high"],
            min(temperature["medium"], humidity["medium"]),
        ),
    ]
    consequents = [85.0, 60.0, 60.0, 20.0]
    activation_sum = sum(activations)
    if activation_sum <= 1e-12:
        return 20.0

    return float(
        sum(
            activation * consequent
            for activation, consequent in zip(activations, consequents)
        ) / activation_sum
    )


def calculate_mamdani(temperature_c=34, humidity_percent=30):
    """Run Mamdani inference and return the defuzzified output."""
    if not (0 <= temperature_c <= 50 and 0 <= humidity_percent <= 100):
        raise ValueError("Temperature or humidity is outside its universe of discourse.")

    _, control = _libraries()
    simulation = control.ControlSystemSimulation(build_mamdani_system())
    simulation.input["temperature"] = temperature_c
    simulation.input["humidity"] = humidity_percent
    simulation.compute()
    return float(simulation.output["additive"])


def response_surface(resolution=21):
    """Generate output matrices to visualize both controller response surfaces.

    The function evaluates a grid of temperatures and humidity levels,
    calculating the Mamdani and Sugeno responses at every point.
    """
    if resolution < 2:
        raise ValueError("The response-surface resolution must be at least two.")

    _, control = _libraries()
    temperatures = np.linspace(0, 50, resolution)
    humidity_values = np.linspace(0, 100, resolution)
    mamdani_values = np.zeros((resolution, resolution))
    sugeno_values = np.zeros_like(mamdani_values)

    simulation = control.ControlSystemSimulation(
        build_mamdani_system(),
        cache=False,
    )
    for row, temperature in enumerate(temperatures):
        for column, humidity in enumerate(humidity_values):
            simulation.input["temperature"] = float(temperature)
            simulation.input["humidity"] = float(humidity)
            simulation.compute()
            mamdani_values[row, column] = float(simulation.output["additive"])
            sugeno_values[row, column] = calculate_sugeno(
                float(temperature),
                float(humidity),
            )

    return temperatures, humidity_values, mamdani_values, sugeno_values
