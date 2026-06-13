from pydantic import BaseModel, Field
from typing import List
from typing_extensions import TypedDict, Literal, Any, Optional
# from transformers import Optional

from pydantic import BaseModel, Field
from typing import Optional, List, Literal

class PinRef(BaseModel):
    """Reference to a component pin."""
    component_ref: str = Field(..., description="Component reference, e.g., 'U1'")
    pin_number: str = Field(..., description="Pin number, e.g., '8' or 'VCC'")

class Component(BaseModel):
    """
    Unified Component: part_number is the canonical field (m1/notebook primary).
    part_number is kept as an agent.py alias — both are accepted on input and
    part_number is always populated so downstream consumers never see None.
    """
    ref: str 
    type: str = Field(..., description="Component category/type")
    part_number: Optional[str] = Field(None, description="Part number")
    manufacturerPN: Optional[str] = Field(None, description="Manufacturer PN")
    value: str | None = None
    footprint: Optional[str] = None
    pins: Optional[List[str]] = Field(default_factory=list, description="Pin list")
    metadata: Optional[List[str]] = Field(
        default_factory=list,
        description="Free-form metadata notes (key: value)"
    )
class Net(BaseModel):
    name: str = Field(..., description="Net name — global or signal name")
    net_type: str   # signal, power, ground
    connected_pins: List[PinRef]

class ChecklistItem(BaseModel):
    """Represents a single item requiring human validation"""
    type: Literal["missing", "low_confidence", "alternatives"] = Field(...)
    question: str = Field(...)
    category: str = Field(...)
    current_value: Optional[str] = Field(None)
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    priority: int = Field(...)
    rationale: Optional[str] = Field(None)

class CircuitSpec(BaseModel):
    title: str
    description: str
    components: List[Component]
    nets: List[Net]
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    needs_validation: bool
    checklist: List[ChecklistItem] = Field(default_factory=list)

    
