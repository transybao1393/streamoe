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
//! - [`tools`]: tool calling (`tools`, `tool_choice`): the plan per
//!   request, the constrained calls, the calls parsed out of the answer.
//! - [`sequence`]: one sequence on a context (`Sequence`): admit a
//!   prompt (reuse, checkpoints, disk cache), prefill, checkpoint.
//! - [`answer`]: the decode side of one request (`Answer`), fed one row
//!   of logits at a time.
//! - `session` (feature `engine`): `Session`, one conversation on a
//!   model with `chat(&messages, &params, on_delta)`.
//!
//! Without the `engine` feature the crate does not depend on the
//! engine: it builds and tests on its own, and a front end chooses the
//! model through its own `streammoe` dependency (and the template with
//! [`template::Kind::for_build`]). [`sequence::Sequence`] calls the
//! engine through the [`sequence::EvalCtx`] trait, which the `engine`
//! feature implements for `streammoe::Ctx`. That feature selects no
//! model: the program that enables it also enables one `model-*`
//! feature on its own `streammoe` dependency (Cargo merges the two).
//!
//! ```
//! use std::collections::HashMap;
//! use streammoe_chat_core::sampler::{self, Params, Rng};
//! use streammoe_chat_core::stop::{self, Scan};
//! use streammoe_chat_core::template::{self, Kind, Message, Role};
//!
//! let kind = Kind::for_build(false, true, false); // a Nemotron-H build
//! let msgs = [Message::new(Role::User, "Hi")];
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

pub mod answer;
pub mod cache;
pub mod cli;
pub mod constrain;
#[cfg(feature = "engine")]
pub mod engine;
pub mod lookup;
pub mod reuse;
pub mod sampler;
pub mod sequence;
#[cfg(feature = "engine")]
pub mod session;
pub mod stop;
pub mod template;
pub mod tok;
pub mod tools;
