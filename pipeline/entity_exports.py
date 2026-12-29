"""Export original household and child entities without merging their source fields."""


def entity_tables(context, households, children):
    household_source = context.reports.get("household_source")
    child_source = context.reports.get("child_source")
    if household_source is None:
        household_source = households[["KEY"]].copy()
    if child_source is None:
        child_source = children[["child_KEY", "KEY"]].rename(
            columns={"child_KEY": "KEY", "KEY": "PARENT_KEY"}
        )
    for source, evidence, identifier, label in [
        (household_source, households, "KEY", "household"),
        (child_source, children, "child_KEY", "child"),
    ]:
        if source.KEY.duplicated().any() or source.KEY.fillna("").eq("").any():
            raise ValueError(f"{label} source identifiers must be unique and populated")
        if set(source.KEY) != set(evidence[identifier]):
            raise ValueError(f"{label} exports do not conserve source records")

    # Source columns stay in their own entity's namespace. Rename on collision
    # rather than silently dropping original form answers.
    def attach(source, evidence, identifier):
        source = source.copy()
        collisions = (set(source) & set(evidence)) - {identifier}
        source = source.rename(columns={c: f"source_{c}" for c in collisions})
        return source.merge(evidence, on=identifier, how="left", validate="one_to_one")

    hh = attach(household_source, households, "KEY")
    detail = children.rename(columns={"KEY": "household_KEY", "child_KEY": "KEY"}).copy()
    child = attach(child_source, detail, "KEY")
    child["child_KEY"] = child.KEY
    for data, level in [(hh, "household"), (child, "child")]:
        data["record_source"] = level
        data["has_flags"] = data.hh_flagged if level == "household" else data.pipeline_flagged
        if level == "household":
            data["flag_reasons"] = data.hh_flag_reasons
        else:
            data["flag_reasons"] = [
                ";".join(sorted(set(filter(None, (h + ";" + c).split(";")))))
                for h, c in zip(data.hh_flag_reasons, data.child_flag_reasons)
            ]
    return hh, child
