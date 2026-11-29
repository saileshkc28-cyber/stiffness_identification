"""Sensor readings u and their slopes J[i, k] = du_i / dalpha_k at one alpha.

Two methods:
  "adjoint"            1 primal solve, then 1 adjoint solve per sensor through the
                       Kratos SystemIdentificationApplication. Kratos gives the
                       YOUNG_MODULUS sensitivity of every element; summed over zone k and
                       multiplied by zone k's E_ref this is du_i / dalpha_k.
  "finite_difference"  central differences, step 0.01 in alpha, as in
                       check_information.py: 1 + 2 * n_zones primal solves.

The adjoint model follows the one-zone adjoint on solver/population_gradient: the
adjoint nodal variables are added to the primal model part before the mdpa is read,
the adjoint model part AdjointStructure shares nodes and Properties with the primal
(ConnectivityPreserveModeler), and the primal DISPLACEMENT / ROTATION fixities are
moved to ADJOINT_DISPLACEMENT / ADJOINT_ROTATION.

Run from the case's bayesian_inference folder, like KratosForwardModel.
"""
import json

import numpy as np
import KratosMultiphysics as Kratos
from kratos_forward_model import KratosForwardModel

H = 0.01                   # absolute step in alpha for the central difference
ADJOINT_MODEL_PART = "AdjointStructure"
SENSOR_MODEL_PART = "AdjointSensors"
SENSITIVITY_PART = "AllZones"   # every element, in AdjointStructure
E_SHARED_TOL = 1e-12       # E seen by the adjoint elements vs E set on the primal
SENSOR_TOL = 1e-6          # Kratos sensor value vs our reading, relative to max |u|


class AdjointSensitivity:
    def __init__(self, settings, method="adjoint"):
        """settings: BayesianParameters.json as Kratos.Parameters."""
        if method not in ("adjoint", "finite_difference"):
            raise RuntimeError(f"unknown sensitivity method '{method}': "
                               "use 'adjoint' or 'finite_difference'")
        self.method = method
        self.entries = [settings["parameters"][i] for i in range(settings["parameters"].size())]
        self.zone_names = [e["name"].GetString() for e in self.entries]
        self.n_zones = len(self.entries)

        fm_settings = settings["forward_model"]
        fm_settings.ValidateAndAssignDefaults(KratosForwardModel.GetDefaultParameters())
        self.sensor_file = fm_settings["sensor_data_file"].GetString()
        with open(self.sensor_file) as f:
            self.sensor_names = [s["name"] for s in json.load(f)["list_of_sensors"]]
        with open(fm_settings["primal_parameters_file"].GetString()) as f:
            self.primal = Kratos.Parameters(f.read())

        model = Kratos.Model()
        if method == "adjoint":
            self._add_adjoint_variables(model)
        self.model = model
        self.fm = KratosForwardModel(model, fm_settings, self.entries)
        self.refs = np.array(self.fm.refs, float)
        if len(self.fm.located) != len(self.sensor_names):
            raise RuntimeError(f"{self.sensor_file} lists {len(self.sensor_names)} sensors, "
                               f"the forward model located {len(self.fm.located)}")

        self.n_primal = 0      # primal solves for u
        self.n_adjoint = 0     # adjoint solves
        self.n_fd = 0          # primal solves for finite differences
        self.adjoint = None
        if method == "adjoint":
            self._build_adjoint()

    # ---- primal -----------------------------------------------------------
    def _add_adjoint_variables(self, model):
        """Create the primal root model part before the forward model reads the mdpa,
        with what the adjoint solver adds on top of the primal variables. The adjoint
        model part shares this variables list and these nodes, and Kratos refuses to
        add a variable once nodes exist."""
        import KratosMultiphysics.StructuralMechanicsApplication as SMA

        solver = self.primal["solver_settings"]
        if not solver.Has("domain_size"):
            raise RuntimeError("no domain_size in the primal solver settings")
        root = model.CreateModelPart(solver["model_part_name"].GetString())
        # MechanicalSolver sets DOMAIN_SIZE only on a part it creates itself
        root.ProcessInfo.SetValue(Kratos.DOMAIN_SIZE, solver["domain_size"].GetInt())
        root.AddNodalSolutionStepVariable(SMA.ADJOINT_DISPLACEMENT)
        if self._rotation_dofs():
            root.AddNodalSolutionStepVariable(SMA.ADJOINT_ROTATION)
        root.AddNodalSolutionStepVariable(Kratos.SHAPE_SENSITIVITY)
        root.AddNodalSolutionStepVariable(SMA.TEMPERATURE_SENSITIVITY)

    def _rotation_dofs(self):
        solver = self.primal["solver_settings"]
        return solver["rotation_dofs"].GetBool() if solver.Has("rotation_dofs") else False

    def solve(self, alpha):
        """One primal solve; the sensor readings."""
        self.n_primal += 1
        return np.asarray(self.fm.Evaluate(np.asarray(alpha, float)), float)

    # ---- adjoint model ----------------------------------------------------
    def _check_zones(self):
        """Every element in exactly one zone, and E is the control variable."""
        for e in self.entries:
            if e["control_variable"].GetString() != "YOUNG_MODULUS":
                raise RuntimeError(f"{e['name'].GetString()}: the adjoint gives "
                                   "YOUNG_MODULUS sensitivities only, control variable is "
                                   f"{e['control_variable'].GetString()}")
        count = np.zeros(len(self.fm.cells), int)
        for zone in self.fm.zones:
            np.add.at(count, zone[3], 1)
        if np.any(count > 1):
            raise RuntimeError(f"{int((count > 1).sum())} elements belong to more than one "
                               "zone: the zones must not overlap")
        if np.any(count == 0):
            raise RuntimeError(f"{int((count == 0).sum())} elements belong to no zone: "
                               "every element must be in exactly one zone")

    def _entity_names(self):
        """Element and condition names: from a modeler that names them, else from the
        'Begin Elements <name>' / 'Begin Conditions <name>' lines of the mdpa. One type
        of each is allowed."""
        elements, conditions = set(), set()
        modelers = self.primal["modelers"] if self.primal.Has("modelers") else None
        mdpa = None
        for i in range(modelers.size() if modelers else 0):
            p = modelers[i]["Parameters"]
            if p.Has("element_name"):
                elements.add(p["element_name"].GetString())
            if p.Has("condition_name"):
                conditions.add(p["condition_name"].GetString())
            if p.Has("input_filename"):
                mdpa = p["input_filename"].GetString()
        imp = self.primal["solver_settings"]["model_import_settings"]
        if mdpa is None and imp.Has("input_filename"):
            mdpa = imp["input_filename"].GetString()
        if mdpa is not None:
            with open(mdpa + ".mdpa") as f:
                for line in f:
                    words = line.split("//")[0].split()
                    if len(words) >= 3 and words[0] == "Begin":
                        if words[1] == "Elements":
                            elements.add(words[2])
                        elif words[1] == "Conditions":
                            conditions.add(words[2])
        for kind, names in (("element", elements), ("condition", conditions)):
            if len(names) != 1:
                raise RuntimeError(f"need exactly one {kind} type for the adjoint model, "
                                   f"found {sorted(names) or 'none'}")
        return elements.pop(), conditions.pop()

    def _adjoint_constraints(self, root_name):
        """The primal DISPLACEMENT / ROTATION fixities on ADJOINT_DISPLACEMENT /
        ADJOINT_ROTATION, same sub model parts and components, value 0. Anything else
        in the primal constraint list is refused rather than skipped."""
        procs = self.primal["processes"]["constraints_process_list"]
        out = []
        for i in range(procs.size()):
            p = procs[i]
            if p["process_name"].GetString() != "AssignVectorVariableProcess":
                raise RuntimeError(f"unexpected primal constraint process "
                                   f"{p['process_name'].GetString()}")
            par = p["Parameters"]
            variable = par["variable_name"].GetString()
            if variable not in ("DISPLACEMENT", "ROTATION"):
                raise RuntimeError(f"unexpected primal constraint on {variable}")
            head, dot, tail = par["model_part_name"].GetString().partition(".")
            if head != root_name:
                raise RuntimeError(f"primal constraint on {head}{dot}{tail} is outside "
                                   f"{root_name}")
            constrained = [par["constrained"][k].GetBool() for k in range(3)]
            out.append({
                "python_module": "assign_vector_variable_process",
                "kratos_module": "KratosMultiphysics",
                "process_name": "AssignVectorVariableProcess",
                "Parameters": {
                    "model_part_name": ADJOINT_MODEL_PART + dot + tail,
                    "variable_name": "ADJOINT_" + variable,
                    "value": [0.0 if c else None for c in constrained],
                    "constrained": constrained,
                    "interval": json.loads(par["interval"].WriteJsonString()),
                },
            })
        return out

    def _adjoint_parameters(self, constraints):
        """SystemIdentificationStaticAnalysis parameters, built here. No materials
        file: the Properties come shared from the primal model part."""
        solver = self.primal["solver_settings"]
        problem = self.primal["problem_data"]
        return Kratos.Parameters(json.dumps({
            "problem_data": {
                "problem_name": "adjoint_sensitivity",
                "parallel_type": problem["parallel_type"].GetString(),
                "echo_level": 0,
                "start_time": problem["start_time"].GetDouble(),
                "end_time": problem["end_time"].GetDouble(),
            },
            "solver_settings": {
                "solver_type": "adjoint_static",
                "analysis_type": "linear",
                "model_part_name": ADJOINT_MODEL_PART,
                "domain_size": solver["domain_size"].GetInt(),
                "echo_level": 0,
                "time_stepping": json.loads(solver["time_stepping"].WriteJsonString()),
                # the adjoint linear strategy raises on either of these being true
                "compute_reactions": False,
                "move_mesh_flag": False,
                "rotation_dofs": self._rotation_dofs(),
                "model_import_settings": {"input_type": "use_input_model_part"},
                "response_function_settings": {
                    "perturbation_size": 1e-8,
                    "adapt_perturbation_size": True,
                },
                "sensitivity_settings": {
                    "sensitivity_model_part_name": SENSITIVITY_PART,
                    "element_data_value_sensitivity_variables": ["YOUNG_MODULUS"],
                    "build_mode": "static",
                },
                "linear_solver_settings":
                    json.loads(solver["linear_solver_settings"].WriteJsonString()),
            },
            "processes": {
                "constraints_process_list": constraints,
                "loads_process_list": [],
                "list_other_processes": [],
            },
            "output_processes": {},
        }))

    def _build_adjoint(self):
        from KratosMultiphysics.SystemIdentificationApplication.sensor_sensitivity_solvers \
            .system_identification_static_analysis import SystemIdentificationStaticAnalysis
        from KratosMultiphysics.SystemIdentificationApplication.utilities.sensor_utils \
            import CreateSensors

        self._check_zones()
        primal_mp = self.fm.root
        root_name = primal_mp.Name

        # adjoint model part: same nodes, Properties and ProcessInfo, new elements and
        # conditions with the primal ids, replaced by their adjoint counterparts in
        # Initialize below
        element_name, condition_name = self._entity_names()
        adjoint_mp = self.model.CreateModelPart(ADJOINT_MODEL_PART)
        Kratos.ConnectivityPreserveModeler().GenerateModelPart(
            primal_mp, adjoint_mp, element_name, condition_name)
        part = adjoint_mp.CreateSubModelPart(SENSITIVITY_PART)
        part.AddNodes([n.Id for n in adjoint_mp.Nodes])
        part.AddElements([e.Id for e in adjoint_mp.Elements])
        print(f"{ADJOINT_MODEL_PART} generated with {element_name} / {condition_name}")

        self.adjoint = SystemIdentificationStaticAnalysis(
            self.model, self._adjoint_parameters(self._adjoint_constraints(root_name)))
        try:
            self.adjoint.Initialize()
        except Exception as error:
            raise RuntimeError(
                f"adjoint set-up failed for primal element {element_name} / condition "
                f"{condition_name}: Kratos may have no adjoint counterpart for these types. "
                "Use \"sensitivity\": \"finite_difference\" in the surrogate block of "
                f"case.json instead. Kratos said: {error}") from error

        # E changes between solves, so the adjoint left-hand side is rebuilt every solve
        self.adjoint._GetSolver()._GetSolutionStrategy().SetRebuildLevel(1)

        # each zone's sub model part in AdjointStructure, after the replacement
        self.zone_parts = []
        for e in self.entries:
            head, _, tail = e["target_sub_model_part"].GetString().partition(".")
            if head != root_name:
                raise RuntimeError(f"zone {head}.{tail} is outside {root_name}")
            mp = adjoint_mp
            for name in tail.split("."):
                if not mp.HasSubModelPart(name):
                    raise RuntimeError(f"zone {head}.{tail} has no counterpart in "
                                       f"{ADJOINT_MODEL_PART}")
                mp = mp.GetSubModelPart(name)
            self.zone_parts.append(mp)

        # sensors on the adjoint model part, from the same sensor file
        with open(self.sensor_file) as f:
            sensor_list = Kratos.Parameters(f.read())["list_of_sensors"]
        self.sensors = CreateSensors(self.model.CreateModelPart(SENSOR_MODEL_PART), adjoint_mp,
                                     [sensor_list[i] for i in range(sensor_list.size())])
        if [s.GetName() for s in self.sensors] != self.sensor_names:
            raise RuntimeError(f"sensor order differs: {[s.GetName() for s in self.sensors]} "
                               f"vs {self.sensor_names}")
        for s in self.sensors:
            s.Initialize()
        self.sens_var = Kratos.KratosGlobals.GetVariable("YOUNG_MODULUS_SENSITIVITY")

    # ---- slopes -----------------------------------------------------------
    def finite_difference(self, alpha):
        """Central differences, 2 * n_zones primal solves."""
        alpha = np.asarray(alpha, float)
        if np.any(alpha - H <= 0.0):
            raise RuntimeError(f"alpha {alpha} too small for the step {H}")
        J = np.zeros((len(self.sensor_names), self.n_zones))
        for k in range(self.n_zones):
            step = np.zeros(self.n_zones)
            step[k] = H
            up = np.asarray(self.fm.Evaluate(alpha + step), float)
            down = np.asarray(self.fm.Evaluate(alpha - step), float)
            self.n_fd += 2
            J[:, k] = (up - down) / (2 * H)
        return J

    def _adjoint_slopes(self, alpha, u):
        """One adjoint solve per sensor, right after the primal solve at alpha."""
        primal_mp = self.fm.root
        u_kratos = np.array([s.CalculateValue(primal_mp) for s in self.sensors])
        if np.abs(u_kratos - u).max() > SENSOR_TOL * np.abs(u).max():
            raise RuntimeError(f"Kratos sensors read {u_kratos}, the forward model reads {u}: "
                               "the adjoint would differentiate a different reading")
        # the adjoint elements must see the E set on the primal (shared Properties)
        for k, mp in enumerate(self.zone_parts):
            e_elem = np.array([el.Properties[Kratos.YOUNG_MODULUS] for el in mp.Elements])
            e_set = alpha[k] * self.refs[k]
            if np.abs(e_elem - e_set).max() > E_SHARED_TOL * e_set:
                raise RuntimeError(f"zone {k + 1}: adjoint elements see E in "
                                   f"[{e_elem.min():.6e}, {e_elem.max():.6e}] Pa, "
                                   f"primal E = {e_set:.6e} Pa")
        # Kratos stores minus du/dE_e; dE_e/dalpha_k = E_ref_k for e in zone k
        J = np.zeros((len(self.sensor_names), self.n_zones))
        for i, s in enumerate(self.sensors):
            self.adjoint.CalculateGradient(s)
            self.n_adjoint += 1
            for k, mp in enumerate(self.zone_parts):
                J[i, k] = -self.refs[k] * sum(el.GetValue(self.sens_var) for el in mp.Elements)
        return J

    def evaluate(self, alpha):
        """u (n_sensors) and J (n_sensors x n_zones) at alpha, with the chosen method."""
        alpha = np.asarray(alpha, float)
        if alpha.size != self.n_zones:
            raise RuntimeError(f"alpha has {alpha.size} values for {self.n_zones} zones")
        u = self.solve(alpha)
        if self.method == "adjoint":
            return u, self._adjoint_slopes(alpha, u)
        return u, self.finite_difference(alpha)

    def counts(self):
        return {"primal": self.n_primal, "adjoint": self.n_adjoint,
                "finite_difference": self.n_fd}

    def Finalize(self):
        if self.adjoint is not None:
            self.adjoint.Finalize()
        self.fm.Finalize()
