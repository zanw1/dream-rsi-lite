use serde::{Deserialize, Serialize};

/// Weights used to convert recorded usage into comparable replay cost units.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CostConfig {
    #[serde(default)]
    pub input_token_weight: f64,
    #[serde(default)]
    pub cache_read_input_weight: f64,
    #[serde(default)]
    pub output_token_weight: f64,
    #[serde(default)]
    pub eval_call_weight: f64,
    #[serde(default = "default_fallback_weight")]
    pub fallback_cost_unit_weight: f64,
    #[serde(default)]
    pub wall_second_weight: f64,
    #[serde(default)]
    pub gpu_second_weight: f64,
    #[serde(default = "default_unit_scale")]
    pub unit_scale: f64,
    #[serde(default)]
    pub price_table_id: Option<String>,
    #[serde(default)]
    pub as_of: Option<String>,
    #[serde(default)]
    pub require_complete_usage: bool,
}

impl Default for CostConfig {
    fn default() -> Self {
        Self {
            input_token_weight: 0.0,
            cache_read_input_weight: 0.0,
            output_token_weight: 0.0,
            eval_call_weight: 0.0,
            fallback_cost_unit_weight: 1.0,
            wall_second_weight: 0.0,
            gpu_second_weight: 0.0,
            unit_scale: 1.0,
            price_table_id: None,
            as_of: None,
            require_complete_usage: false,
        }
    }
}

impl CostConfig {
    /// Reject invalid weights before they can silently corrupt replay scores.
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("input_token_weight", self.input_token_weight),
            ("cache_read_input_weight", self.cache_read_input_weight),
            ("output_token_weight", self.output_token_weight),
            ("eval_call_weight", self.eval_call_weight),
            ("fallback_cost_unit_weight", self.fallback_cost_unit_weight),
            ("wall_second_weight", self.wall_second_weight),
            ("gpu_second_weight", self.gpu_second_weight),
            ("unit_scale", self.unit_scale),
        ] {
            let valid = if name == "unit_scale" {
                value.is_finite() && value > 0.0
            } else {
                value.is_finite() && value >= 0.0
            };
            if !valid {
                return Err(format!(
                    "{name} must be finite and {}",
                    if name == "unit_scale" {
                        "positive"
                    } else {
                        "non-negative"
                    }
                ));
            }
        }
        let uses_price_weights = self.input_token_weight > 0.0
            || self.cache_read_input_weight > 0.0
            || self.output_token_weight > 0.0
            || self.eval_call_weight > 0.0
            || self.wall_second_weight > 0.0
            || self.gpu_second_weight > 0.0;
        if uses_price_weights && self.price_table_id.as_deref().is_none_or(str::is_empty) {
            return Err("price_table_id is required when usage weights are non-zero".to_string());
        }
        if uses_price_weights && self.as_of.as_deref().is_none_or(str::is_empty) {
            return Err("as_of is required when usage weights are non-zero".to_string());
        }
        Ok(())
    }

    /// List weighted usage fields missing from one evaluation.
    pub fn missing_weighted_components(
        &self,
        evaluation: &crate::model::EvaluationRecord,
    ) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if self.input_token_weight > 0.0 && evaluation.input_tokens.is_none() {
            missing.push("input_tokens");
        }
        if self.cache_read_input_weight > 0.0 && evaluation.cache_read_input_tokens.is_none() {
            missing.push("cache_read_input_tokens");
        }
        if self.output_token_weight > 0.0 && evaluation.output_tokens.is_none() {
            missing.push("output_tokens");
        }
        if self.eval_call_weight > 0.0
            && evaluation.eval_calls_billed.is_none()
            && evaluation.eval_calls_attempted.is_none()
        {
            missing.push("eval_calls");
        }
        if self.wall_second_weight > 0.0 && evaluation.wall_seconds.is_none() {
            missing.push("wall_seconds");
        }
        if self.gpu_second_weight > 0.0 && evaluation.gpu_seconds.is_none() {
            missing.push("gpu_seconds");
        }
        missing
    }
}

fn default_fallback_weight() -> f64 {
    1.0
}

fn default_unit_scale() -> f64 {
    1.0
}
