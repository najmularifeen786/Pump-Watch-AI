"""Raw, single-inspection request. Nullable fields still require explicit keys."""
from datetime import datetime
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

EXAMPLE = dict(date_recorded="3/14/13", longitude=35.8, latitude=-6.2,
               amount_tsh=0, gps_height=1100, population=250, construction_year=2005,
               scheme_name=None, funder="Government Of Tanzania", installer="DWE",
               basin="Internal", region="Dodoma", lga="Kondoa", ward="Kolo",
               public_meeting=True, scheme_management="VWC", permit=True,
               extraction_type="india mark ii", management="vwc", payment_type="never pay",
               water_quality="soft", source="shallow well", waterpoint_type="hand pump")

Text = Annotated[str, Field(max_length=512)]
Flag = bool | Literal["True","False","true","false","None",""] | None


class Survey(BaseModel):
    """One inspection. Supply null for unknowns. Novel names are screened by reliability."""
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False,
                              json_schema_extra={"examples":[EXAMPLE]})
    date_recorded: str | None = Field(description="Source month/day/two-digit year, e.g. 3/14/13")
    longitude: float | None = Field(ge=-180, le=180)
    latitude: float | None = Field(ge=-90, le=90)
    amount_tsh: float | None = Field(ge=0)
    gps_height: float | None
    population: int | None = Field(ge=0)
    construction_year: int | None = Field(ge=0, le=9999)
    scheme_name: Text | None
    funder: Text | None
    installer: Text | None
    basin: Text | None
    region: Text | None
    lga: Text | None
    ward: Text | None
    public_meeting: Flag
    scheme_management: Text | None
    permit: Flag
    extraction_type: Text | None
    management: Text | None
    payment_type: Text | None
    water_quality: Text | None
    source: Text | None
    waterpoint_type: Text | None

    @field_validator("date_recorded")
    @classmethod
    def check_date(cls, value):
        if value is not None:
            datetime.strptime(value, "%m/%d/%y")
        return value
