import json
from pydantic import BaseModel, Field


class PlantCareCard(BaseModel):

    common_name: str = Field(description="The most common name of the plant.")
    latin_name: str = Field(description="The scientific or Latin binomial name of the plant.")
    plant_family: str = Field(description="The family the plant belongs to.")

    care_difficulty: str = Field(
        description="Difficulty of care, e.g., 'Easy', 'Medium', 'Hard'."
    )

    lighting: str = Field(
        description="Ideal lighting conditions (e.g., 'Bright, indirect light', 'Low light tolerant')."
    )

    watering: str = Field(
        description="Watering frequency and advice (e.g., 'Water every 2-3 weeks, allow soil to dry out completely')."
    )

    soil_type: str = Field(
        description="Recommended soil mix (e.g., 'Well-draining cactus/succulent mix')."
    )

    humidity: str = Field(
        description="Ideal humidity level (e.g., 'Average home humidity is fine', 'Prefers high humidity')."
    )

    is_toxic: bool = Field(
        description="Specifies if the plant is toxic to pets (cats, dogs) or humans."
    )

    fun_fact: str = Field(
        description="A brief, interesting fact about the plant."
    )

print("--- PlantCareCard Pydantic Schema Defined ---")
print(json.dumps(PlantCareCard.model_json_schema(), indent=2))