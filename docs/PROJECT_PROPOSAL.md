Title: Trust-Aware Context Management for AI Agents
Team Members and Roles:
•	Saamarth: Learned evidence selection: Design, train, and integrate the sentence-level evidence-selection classifier.
•	Walter: Dataset and task evaluation: Develop training and evaluation of examples, coordinate annotation, and measure evidence of retention and task completion.
•	Krish: Context compression: Implement prompted and rule-based baselines and integrate evidence of selection with summarization.
•	Gautam: Security evaluation: Develop prompt-injection and memory-poisoning test cases and evaluate unauthorized behavior across repeated compression.
•	Jonathan: Authority protections and infrastructure: Implement source tagging, fixed authority protections, and the shared experiment framework; coordinate system integration.
Description of the problem 

Agents summarize interaction histories to fit limited context windows. A summary may preserve an instruction embedded in an external document while losing its source, causing the agent to treat document content as user authorization. Instruction hierarchy, memory poisoning, and compaction provenance are already studied [1-4]. We will investigate whether a learned method for selecting context retains useful evidence and supports successful task completion better than prompted or rule-based methods across repeated compression, while using the same token budget and fixed rules for preserving instruction authority.

	We will build a context manager that separates user goals, external evidence, and agent inferences. Fixed rules will preserve applicable user instructions and action restrictions. The runtime will assign source IDs and authority labels, which retained content and summaries will inherit, while references to original sources remain available for auditing. A lightweight sentence-level classifier will learn to rank supporting evidence by task relevance using synthetic, human-audited examples with known required evidence. The classifier will choose which supporting information to retain within the remaining token budget, while leaving authority labels and protected instructions unchanged. All retained content and metadata will count toward the budget. We will compare learned and rule-based evidence of selection under identical authority protections to evaluate task performance and security across repeated compression. The proposed contribution is a controlled study of this tradeoff and a learned retention method that extends existing provenance-preserving approaches [4]
Preliminary plan (milestones)
Weeks 1 & 2 (Sep 14 – Sep 25): Initial Research, Research Papers  
Weeks 3–5 (Sep 28–Oct 16): Implement the initial context manager and baseline methods. Prepare training and evaluation examples, including clean tasks and tasks containing embedded instructions. Run preliminary tests.
Week 6 (Oct 19 – Oct 23): Project report due, followed by a mid-project debriefing to discuss Phase 1 progress, identify areas for improvement, and outline the next steps
Weeks 7–8 (Oct 26–Nov 6): Train and integrate the evidence-selection classifier. Compare its behavior with baseline methods and resolve implementation issues.
Weeks 9–10 (Nov 9–Nov 20): Complete the main experiments across repeated compression cycles and token budgets. Analyze task performance, security failures, and retained evidence, and begin drafting the final report.
Week 11 (Nov 23 – Nov 27): Thanksgiving break
Week 12 (Nov 30–Dec 4): Finalize the analysis, report, and presentation. Organize the code and experimental results for reproducibility and complete final project checks.

Paper List (References)
[1] E. Wallace et al., “The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions,” arXiv preprint arXiv:2404.13208, 2024.
https://arxiv.org/abs/2404.13208
[2] E. Debenedetti et al., “AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents,” arXiv preprint arXiv:2406.13352, 2024.
https://arxiv.org/abs/2406.13352
[3] S. S. Srivastava and H. He, “MemoryGraft: Persistent Compromise of LLM Agents via Poisoned Experience Retrieval,” arXiv preprint arXiv:2512.16962, 2025.
https://arxiv.org/abs/2512.16962
[4] M. Hjazeen, “Context Compaction Provenance (CCP) Lab: Measuring Trust-Boundary Drift in LLM Agent Context Compaction,” SSRN Electronic Journal, 2026.
https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6933161
[5] T. Sharma, “SMSR: Certified Defence Against Runtime Memory Poisoning in Persistent LLM Agent Systems,” arXiv preprint arXiv:2606.12703, 2026.
https://arxiv.org/abs/2606.12703
[6] K. Greshake et al., “Not What You’ve Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection,” Proceedings of the ACM Workshop on Artificial Intelligence and Security (AISec), 2023.
https://arxiv.org/abs/2302.12173
[7] Z. Liu, Z. Zhang, and D. She, “Safe to Check, Unsafe to Use: Relinking at the Compression Boundary of LLM Agents,” arXiv preprint arXiv:2606.21732, 2026.
https://arxiv.org/abs/2606.21732
[8] Z. Liu, Z. Zhang, Y. Xie, and D. She, “When Compression Becomes an Attack Surface: Black-Box Attacks on Prompt-Compressed LLM Agents,” arXiv preprint arXiv:2510.22963, 2025.
https://arxiv.org/abs/2510.22963
[9] C. Ye, J. Cui, and D. Hadfield-Menell, “Prompt Injection as Role Confusion,” Proceedings of the International Conference on Machine Learning (ICML), 2026.
https://arxiv.org/abs/2603.12277
[10] Y. Wang et al., “From Agent Traces to Trust: Evidence Tracing and Execution Provenance in LLM Agents,” arXiv preprint arXiv:2606.04990, 2026.
https://arxiv.org/abs/2606.04990
[11] S. Dong et al., “Memory Injection Attacks on LLM Agents via Query-Only Interaction,” Advances in Neural Information Processing Systems (NeurIPS), 2025.
https://arxiv.org/abs/2503.03704
[12] Z. Chen, Z. Xiang, C. Xiao, D. Song, and B. Li, “AgentPoison: Red-Teaming LLM Agents via Poisoning Memory or Knowledge Bases,” Advances in Neural Information Processing Systems (NeurIPS), 2024.
https://arxiv.org/abs/2407.12784
[13] Z. Tan et al., “MemAudit: Post-hoc Auditing of Poisoned Agent Memory via Causal Attribution and Structural Anomaly Detection,” arXiv preprint arXiv:2605.23723, 2026.
https://arxiv.org/abs/2605.23723
[14] P. Dash, T. Ge, A. Jain, T. Shah, and Z. Shang, “From Untrusted Input to Trusted Memory: A Systematic Study of Memory Poisoning Attacks in LLM Agents,” arXiv preprint arXiv:2606.04329, 2026.
https://arxiv.org/abs/2606.04329
[15] Y. Louck, “Securing LLM-Agent Long-Term Memory Against Poisoning: Non-Malleable, Origin-Bound Authority with Machine-Checked Guarantees,” arXiv preprint arXiv:2606.24322, 2026.
https://arxiv.org/abs/2606.24322


