from pydantic import BaseModel, Field


class ClusterResponse(BaseModel):
    status: str
    message: str = ""
    n_clusters: int = 0
    silhouette: float = 0.0
    cluster_sizes: dict[str, int] = Field(default_factory=dict)


class AssocRulesResponse(BaseModel):
    status: str
    message: str = ""
    rules_count: int = 0
    rules: list[dict] = Field(default_factory=list)
