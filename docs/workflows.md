# Pump Watch AI · Architecture and workflows

These diagrams describe the local project. The experiment diagram records completed work. The classroom demonstration runs inference only.

## 1. System architecture

FastAPI loads one verified bundle per application lifespan. The training split supplies the input reference and a fixed SHAP background. The browser receives only the requested response.

```mermaid
flowchart TD
    A["React survey and results"] --> B["Vite proxy"]
    B --> C["FastAPI and Pydantic"]
    C --> D["Shared survey preparation"]
    D --> E["Fitted transformer and XGBoost"]
    E --> F["Three scores and repair rule"]
    F --> G["Reliability assessment"]
    D --> G
    T["Training reference"] --> G
    T --> H["Local TreeSHAP"]
    E --> H
    F --> H
    G --> I["Typed JSON response"]
    H --> I
    I --> A
    C --> J["Health and model metadata"]
    J --> I
```

## 2. Training and evaluation

Group allocation precedes fitting. The three training folds keep repeated descriptions together. Only the selected frozen configuration entered the single final evaluation. No feedback path returns those results to selection.

```mermaid
flowchart TD
    A["Two survey files"] --> B["Validate and join on id"]
    B --> C["Row-wise cleaning and derived fields"]
    C --> D["Group-aware stratified allocation"]
    D --> E["Training 70%"]
    D --> F["Validation 15%"]
    D --> G["Reserved 15%"]
    E --> H["Five weighted baselines"]
    E --> I["Three group folds per profile with fold-local preprocessing"]
    I --> J["Winning profile per family and training refit"]
    I --> K["Out-of-fold temperature trials"]
    H --> L["Validation comparison"]
    J --> L
    K --> L
    F --> L
    L --> M["Freeze XGBoost, preprocessing and decision rule"]
    M --> N["One historical final evaluation"]
    G --> N
```

## 3. User prediction workflow

The latest submitted survey is separate from the editable draft. Reliability runs after prediction. Explanation is optional. Neither changes the predicted label.

```mermaid
flowchart TD
    A["Open dashboard"] --> B{"API ready?"}
    B -->|No| C["Check backend and retry"]
    C --> B
    B -->|Yes| D["Fill 23 fields or select the sample"]
    D --> E{"Survey valid?"}
    E -->|No| D
    E -->|Yes| F["Submit inspection"]
    F --> G["Show final class, probabilities and repair gate"]
    G --> H["Request reliability for the same survey"]
    H --> I["Read uncertainty, warnings and review advice"]
    G --> J["Optional explanation request"]
    J --> K["Inspect signed contributions"]
    I --> L["Return to the retained draft"]
    K --> L
```

## 4. API request and response

The three POST routes share one survey schema. The client makes separate requests for prediction, reliability and explanation. GET health and model information require no survey. Unexpected internal errors return a sanitized 500.

```mermaid
sequenceDiagram
    participant U as React
    participant V as Vite
    participant A as FastAPI
    participant M as Frozen services
    U->>V: POST survey JSON
    V->>A: Forward to requested route
    alt Invalid request
        A-->>V: 422 field errors
    else Resources unavailable
        A-->>V: 503 unavailable
    else Valid survey and ready service
        A->>M: Prepare survey and assess
        M-->>A: Decision and reliability fields
        opt Explanation requested
            A->>M: Acquire explanation lock and verify SHAP
            M-->>A: Contributions or busy signal
        end
        A-->>V: 200 typed response or 503 if busy
    end
    V-->>U: Render response or offer recovery
```
