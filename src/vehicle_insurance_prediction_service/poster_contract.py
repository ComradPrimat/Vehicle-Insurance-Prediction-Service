from typing import Literal

from pydantic import BaseModel, ConfigDict


class Poster(BaseModel):
    model_config = ConfigDict(extra='forbid')
    scene: Literal['alpine', 'city', 'coast']
    decade: Literal[20, 30, 40, 50, 60, 70, 80]
    gender: Literal['Male', 'Female']
    trim: Literal['graphite','silver','blue','onyx','champagne'] = 'silver'
    era: Literal['modern','classic'] = 'modern'
    provider: Literal['flux', 'sd-turbo']
