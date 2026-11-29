import KratosMultiphysics as Kratos

# Modeler for the 3D twin of a 2D beam model, used only by the adjoint in
# adjoint_sensitivity.py (the Kratos adjoint has 3D elements only).
#
# Runs after the mdpa is read and before the solver is built, like
# create_beam_shell_entities_modeler.py, and creates the entities the same way:
# CreateNewElement / CreateNewCondition from the node ids, so they get the 3D geometry of
# the new type (Line3D2) instead of the mdpa's Line2D2. Every element and condition is
# recreated with the same id, nodes and Properties and put back into the same sub model
# parts.


def sub_model_parts(model_part):
    for sub in model_part.SubModelParts:
        yield sub
        yield from sub_model_parts(sub)


class Twin3DEntitiesModeler(Kratos.Modeler):
    def __init__(self, model: Kratos.Model, settings: Kratos.Parameters):
        super().__init__(model, settings)
        self.model = model
        self.settings = settings
        self.settings.ValidateAndAssignDefaults(Kratos.Parameters("""{
            "model_part_name" : "Structure",
            "element_name"    : "CrLinearBeamElement3D2N",
            "condition_name"  : "LineLoadCondition3D2N"
        }"""))

    def SetupModelPart(self) -> None:
        super().SetupModelPart()
        root = self.model[self.settings["model_part_name"].GetString()]
        element_name = self.settings["element_name"].GetString()
        condition_name = self.settings["condition_name"].GetString()

        # what to rebuild: id, node ids, Properties, and sub model part membership
        elements = [(e.Id, [n.Id for n in e.GetNodes()], e.Properties) for e in root.Elements]
        conditions = [(c.Id, [n.Id for n in c.GetNodes()], c.Properties)
                      for c in root.Conditions]
        members = [(sub, [e.Id for e in sub.Elements], [c.Id for c in sub.Conditions])
                   for sub in sub_model_parts(root)]

        for e in root.Elements:
            e.Set(Kratos.TO_ERASE, True)
        root.RemoveElementsFromAllLevels(Kratos.TO_ERASE)
        for c in root.Conditions:
            c.Set(Kratos.TO_ERASE, True)
        root.RemoveConditionsFromAllLevels(Kratos.TO_ERASE)

        for i, nodes, props in elements:
            root.CreateNewElement(element_name, i, nodes, props)
        for i, nodes, props in conditions:
            root.CreateNewCondition(condition_name, i, nodes, props)
        for sub, element_ids, condition_ids in members:
            if element_ids:
                sub.AddElements(element_ids)
            if condition_ids:
                sub.AddConditions(condition_ids)

        Kratos.Logger.PrintInfo(
            "Twin3DEntitiesModeler", "%d elements -> %s, %d conditions -> %s" % (
                len(elements), element_name, len(conditions), condition_name))


def Factory(model: Kratos.Model, settings: Kratos.Parameters) -> Twin3DEntitiesModeler:
    return Twin3DEntitiesModeler(model, settings)
