//! Chat-level code shared by streammoe's front ends (`tools/serve`,
//! streammoe-serve; `tools/chat`, streammoe-chat): everything between
//! an OpenAI-style conversation and the engine's token ids and logits.
//!
//! - [`template`]: chat templates (Qwen3.x, Qwen3-Next, Nemotron-H) for a
//!   `messages` list, chosen at run time by [`template::Kind`].
//! - [`tok`]: the model folder's tokenizer and its end-of-answer tokens.
//! - [`sampler`]: sampling settings and the sampler (penalties, bias,
//!   temperature, top-k, top-p, min-p; seedable).
//! - [`stop`]: stop strings across tokens, held-back partial
//!   characters, the `<think>` reasoning split.
//! - [`lookup`]: prompt-lookup drafting for speculative decoding.
//! - [`reuse`]: prefix reuse along a prompt (slot choice, checkpoints).
//! - [`cache`]: prompt states on disk.
//! - [`constrain`]: structured output (JSON, JSON schema): per step, the
//!   tokens that keep the answer valid.
//!
//! The crate has no model feature and does not depend on the engine:
//! it builds and tests on its own, and a front end chooses the model
//! through its own `streammoe` dependency (and the template with
//! [`template::Kind::for_build`]).
//!
//! ```
//! use std::collections::HashMap;
//! use streammoe_chat_core::sampler::{self, Params, Rng};
//! use streammoe_chat_core::stop::{self, Scan};
//! use streammoe_chat_core::template::{self, Kind, Message, Role};
//!
//! let kind = Kind::for_build(false, true); // a Nemotron-H build
//! let msgs = [Message { role: Role::User, content: "Hi".into() }];
//! let prompt = template::render(kind, &msgs, false);
//! assert!(prompt.ends_with("<|im_start|>assistant\n<think></think>"));
//!
//! // Greedy: the argmax of the logits the engine returned.
//! let p = Params { temperature: 0.0, ..Params::default() };
//! let mut logits = vec![0.1, 2.0, -1.0];
//! let tok = sampler::sample(&mut logits, &p, &HashMap::new(), &mut Rng::seeded(1));
//! assert_eq!(tok, 1);
//!
//! // Stream the decoded text, cutting at a stop string.
//! let stops = vec!["END".to_string()];
//! assert_eq!(stop::scan("Hello END", 0, &stops), Scan::Stop(6));
//! ```

#![warn(missing_docs)]

pub mod cache;
pub mod constrain;
pub mod lookup;
pub mod reuse;
pub mod sampler;
pub mod stop;
pub mod template;
pub mod tok;
