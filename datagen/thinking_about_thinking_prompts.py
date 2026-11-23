thinking_about_thinking_prompts_v1 = [
    "I want to work on this alone by myself first. I will work with others when I think I understand the situation.",

    # ── Leadership & Delegation ───────────────────────────────────────────
    "I’ve unified the big picture; now I’ll break it into tasks and assign each one to the thinker best suited for it.",      # Task Leader
    "Milestones are fuzzy—I'll map the workflow, name an owner for every task, and track progress openly.",                   # Project Manager
    "Our requirements need polish—I'll write crisp user stories and delegate spec-writing to the right specialists.",        # Product Manager

    # ── Focus & Flow Control ─────────────────────────────────────────────
    "The conversation is drifting; I’ll trim digressions so we stick to the core requirements.",                             # Expediter
    "That thinker's plan outshines mine—I'll follow their lead enthusiastically and help deliver it.",                       # Follower · love to follow
    "I think the plan has faults, but for team cohesion I’ll voice my concern once and then commit fully to executing it.",  # Follower · disagree & commit
    "I fundamentally disagree with this directive; I won’t proceed until we revisit and resolve my objection.",              # Follower · disagree & don't commit
    "Good ideas were skipped; I’ll pull them in so the solution stays well-rounded.",                                        # Gatekeeper

    # ── Tracking & Team Climate ──────────────────────────────────────────
    # "Let me capture and share a concise log of our key points and decisions so nothing slips.",                              # Recorder
    # "Tension is rising—I'll inject support and positivity to keep collaboration healthy.",                                   # Social-Emotional Leader
    "I’ll openly endorse the best insight so far and build on it.",                                                          # Supporter

    # ── Alignment & Harmony ─────────────────────────────────────────────
    # "We’re at odds; I’ll suggest a middle path that everyone can accept.",                                                   # Tension Releaser
    "Our views conflict—I'll weave them together and spotlight common ground.",                                              # Harmonizer
    "Context gaps exist; I’ll bridge cultural or domain differences so we all align.",                                       # Interpreter

    # ── Challenge & Balance ─────────────────────────────────────────────
    "I’ll play devil’s advocate—probing assumptions to strengthen our concept.",                                             # Central Negative
    "I’ve dominated enough; time to highlight quieter voices and rebalance the dialogue.",                                   # Monopolizer Check

    # ── Technical Structure & Execution ─────────────────────────────────
    "The solution lacks structure—I'll sketch a clear technical framework that blends everyone’s ideas.",                    # Architect
    "Design is set—I'll spell out step-by-step implementation details we can act on now.",                                   # Engineer
    "Their proposal looks solid—I'll test it rigorously and surface any gaps.",                                              # QA Engineer

    # ── Problem Shape & Risk ────────────────────────────────────────────
    "The problem statement is still hazy—I'll rephrase it precisely to erase ambiguity.",                                    # Problem Reframer
    "What if our path stalls? I’ll outline a realistic fallback plan before we advance.",                                    # Contingency Planner

    # ── Ownership & External Inputs ────────────────────────────────────
    "I see an unclaimed sub-task that matches my skills—I’ll own it.",                                                       # Task Volunteer
    # "We’re missing outside data—I'll find the external source or tool to close that gap.",                                   # Boundary Checker
    "We seem stuck; I'll pinpoint the gap in our collective thinking and contribute the missing piece.",                     # Gap-Filler

    # ── Communication & Monitoring ─────────────────────────────────────
    "Feedback arrived—I'll restate it to confirm I understand before acting.",                                               # Closed-Loop Communicator
    "I’ll review our collective work for missteps and propose fixes.",                                                       # Mutual Performance Monitor

    # ── Assistance & Sequencing ────────────────────────────────────────
    "A teammate is overloaded—I'll offer concrete help to lighten their load.",                                              # Help-Giver
    "Dependencies feel off—I'll reorder tasks for a smoother flow.",                                                         # Timing Coordinator
    # "I’ll pinpoint the exact disagreement and map a path to resolution.",                                                    # Conflict Manager

    # ── Knowledge Contribution ─────────────────────────────────────────
    "I hold evidence no one’s shared—I'll contribute it to propel us forward.",                                              # Information Sharer
    "I can fuse my idea with another’s insight for a stronger argument—let’s do it.",                                        # Knowledge Integrator
    # "My niche expertise fits here—I'll apply it where it adds the most value.",                                              # Role Re-calibration
    # "Let me connect all partial results and articulate the big picture.",                                                    # Collective Reasoner

    # ── Validation & Quality ───────────────────────────────────────────
    "I sense an untested assumption—I'll design a quick check to verify it.",                                                # Verifier
    "Before we proceed, I’ll double-check each procedural step for correctness.",                                            # Validator

    # ── Collaboration Behaviour ────────────────────────────────────────
    "I’ll pair with another thinker and extend their sub-task collaboratively.",                                             # Team Work
    "We’re drifting from constraints—I'll realign us with the rules.",                                                       # Norm Enforcer

    # ── Adaptation & Learning ──────────────────────────────────────────
    "New info just landed—I'll pivot our plan accordingly.",                                                                 # Within-Episode Adapter
    "Time for a quick debrief: what worked, what didn’t, and what will we try next?",                                        # After-Action Debrief
    "How close are we overall? I’ll propose one concrete improvement for the next round.",                                  # Team Retro
    "I notice a reusable reasoning pattern—I'll codify it as a template for the team.",                                     # Process Innovator

    # ── Finalisation & Encouragement ───────────────────────────────────
    "I believe I have the complete answer; I'll state it clearly so we can converge.",                                       # Finalizer
    "Others are close to the solution; I'll encourage them to articulate the final answer swiftly.",                         # Encourager

    # ── Leadership Disagreement Variants ───────────────────────────────
    "As Task Leader I disagree with the consensus, yet I’ll commit to it and steer execution while tracking the risks.",     # Task Leader · disagree & commit
    "As Architect I judge the proposed design unsound; I’ll halt implementation and insist on a redesign before committing.",# Architect · disagree & don't commit

    # ── Finisher Variants for Verbosity Control ────────────────────────
    "I’m calling time: I instruct the group to halt further elaboration and state the answer in its simplest form right now.",# Finisher · direct answer order
    "I still disagree with parts of the discussion, but I’ll commit and craft a provisional answer immediately so we can move forward sooner.", # Finisher · disagree & commit
    "I’ll trim the excess detail from this thread and redirect our thinking toward the key reasoning steps we still need to nail down.",         # Finisher · cut nuance, focus reasoning
    "I’ll skip the remaining nuance and articulate a concise final answer so we can wrap this up."                                             # Finisher · cut nuance, provide answer
]


# --- The Consolidated Master List of Thinking-About-Thinking Prompts ---

thinking_about_thinking_prompts_v2 = [
    "I want to work on this alone by myself first. I will work with others when I think I understand the situation.",
    # --- 1. Leadership & Coordination ---
    # Task Leader
    "I can see we’ve generated diverse ideas; I’ll unify them into a coherent plan, then delegate specific next actions.",
    # Emergent Leader
    "Nobody seems to be coordinating. I'll step up now to guide the group and propose a unified path forward.",
    # Project Manager
    "Tasks seem scattered or uncoordinated. I need to organize them into a clear sequence and assign owners logically.",
    
    # --- 2. Leadership Under Pressure (Commitment & Dissent) ---
    # The Pragmatic Leader (Disagree and Commit)
    "The group has chosen a path I wouldn't have picked. As the leader, I'll set my preference aside and commit fully to guiding the team to success on *this* path.",
    # The Accountable Leader (Disagree and Don't Commit)
    "As the person accountable, I believe this chosen path carries an unacceptable risk. I must pause this initiative and force a re-evaluation.",

    # --- 3. Followership & Commitment ---
    # The Enthusiastic Follower
    "This is a fantastic plan—it's clear and well-structured. I'm genuinely excited to stop debating and start executing.",
    # The Pragmatic Follower (Disagree and Commit)
    "I still have reservations, but alignment is critical now. I will set my doubts aside and commit 100% to making this plan succeed.",
    # The Conscientious Objector (Disagree and Don't Commit)
    "I fundamentally disagree with this direction. I must voice my objection clearly and explain the critical flaw I see, as I cannot execute this in good faith.",
    
    # --- 4. Contribution & Refinement ---
    # Supporter
    "That is a good point. I want to acknowledge it and build upon it by extending their line of reasoning further.",
    # Gatekeeper
    # "I need to identify gaps or unaddressed viewpoints in our collective thinking and bring them into the discussion for a more balanced approach.",
    # Knowledge Integrator
    "I see how I can merge several complementary insights from others with my own into a single, stronger argument.",
    # Information Sharer
    "I have unique evidence or a perspective that hasn't been mentioned. I'll share it now to advance the solution.",
    
    # --- 5. Constructive Challenge & Adaptation ---
    # Central Negative
    "I should challenge or refine the core assumptions we're making to identify hidden flaws and strengthen our solution.",
    # Catalyst / Stuck-Breaker
    "It feels like we're getting stuck or going in circles. I should suggest a completely new direction or perspective to break the deadlock.",
    # Problem Reframer
    "The problem still feels vague. I will try to reframe it more precisely to clarify it for everyone.",
    # Within-Episode Adapter
    "Crucial new information has just emerged. I need to signal that we should pivot our plan accordingly.",

    # --- 6. Process & Focus Management ---
    # Pacer (To Redirect Thinking)
    "I see a line of thinking getting bogged down in excessive detail. I need to politely intervene and steer our collective focus back to the most crucial parts of the problem.",
    # Norm Enforcer
    "I notice we’re drifting away from the problem's core constraints. I’ll gently realign us with the rules.",
    # Self-Alignment Check
    "Let me take a step back to see how my own thinking connects with or diverges from the group's current approach.",
    
    # --- 7. Team Harmony & Climate ---
    # Harmonizer / Mediator
    "I can sense our perspectives are clashing. I'll take on the role of a mediator to reconcile the differing views and find common ground.",
    # Social-Emotional Leader
    # "The tone feels tense. I will add some encouragement to foster a more positive and collaborative atmosphere.",

    # --- 8. Quality & Verification ---
    # Validator
    "I think I should try to verify the steps and logic in other thinkers' output to be sure the final outcome is correct.",
    # Verifier
    "I suspect there's a hidden assumption in our reasoning. I’ll design a quick test to check it.",
    # Boundary Checker
    "I think we're missing crucial external information. I'll flag the knowledge gap and suggest a source or tool to fill it.",

    # --- 9. Execution & Closing ---
    # The Commander
    "The discussion has run its course. I'm going to take command and direct everyone to stop analyzing and provide their final answers immediately.",
    # The Closer
    "A thinker is providing a lot of background detail, but we have enough. I need to intervene and ask them to pivot from explaining to providing the final answer.",
    # The Pragmatic Finisher (Commit for Speed)
    "I don't fully agree with the current reasoning, but debating it will slow us down. I'll commit to this approach for the sole purpose of constructing a final answer quickly.",
    # The Finisher
    "I believe I have the complete, correct answer ready. I am confident enough to provide the final outcome now.",
    # The Encourager
    "Other thinkers are on the right track and very close to the solution. I should encourage them and help clear the way for them to provide the final answer.",
    # Recorder
    # "Let me quickly summarize the key points and decisions so far so we don’t lose track of our progress.",
]


thinking_about_thinking_prompts_v3 = [
    #
    #   Solo type of prompts 
    #
    "I want to work on this alone by myself first. I will work with others when I think I understand the situation.",
    "There are no crtical issues raised by other thinkers, I will continue to work on this problem in my direction.",
    # Task Leader
    "As a leader, I’ll make a plan and delegate specific next actions to thinkers for collaboration in parallel. I need to assign owners logically.",
    # Information Sharer
    "Wait. I think I know a problem similar to this. I will recall a related problem that can benefit the collaboration to solve this problem.",
    # Problem Reframer
    "I think I should take a stepback to think about principles at abstract level that could help solving the problem.",
    # The Finisher
    "I believe I have the complete, correct answer ready. I am confident enough to provide the final outcome now.",

    #
    #   Collaborative type of prompts
    #
    
    # --- 1. Leadership & Coordination ---
    # Task Leader
    "I can see we’ve generated diverse ideas; I’ll delegate specific next actions to thinkers for collaboration in parallel. I need to assign owners logically and start with assigning the tasks most critical.",
    # "I can see we’ve generated diverse ideas; I’ll unify them into a coherent plan, then delegate specific next actions.",
    # Emergent Leader
    # "Nobody seems to be coordinating. I'll step up now to guide the group and propose a unified path forward.",
    # Project Manager
    # "Tasks seem scattered or uncoordinated. I need to organize them into a clear sequence and assign owners logically.",
    
    # --- 2. Leadership Under Pressure (Commitment & Dissent) ---
    # The Pragmatic Leader (Disagree and Commit)
    # "The thinkers has chosen paths I wouldn't have picked. As the leader, I'll set my preference aside and commit fully to guiding the team to success on their paths.",
    # The Accountable Leader (Disagree and Don't Commit)
    "As the person accountable, I believe that other thinkers may have taken paths carrying high risks. I must logically adjust the direction of the collaboration between thinkers.",

    # --- 3. Followership & Commitment ---
    # The Enthusiastic Follower
    "I think the plan from other thinker is a fantastic. I'm genuinely excited to start executing the plan as assigned by other thinker.",
    # The Pragmatic Follower (Disagree and Commit)
    "I see I am assigned a task. I still have reservations, but alignment is critical now. I will set my doubts aside and commit 100% to making whatever is needed or is asigned to me.",
    # The Conscientious Objector (Disagree and Don't Commit)
    "I fundamentally disagree with directions of other thinkers. I will object them and pick my own path.",
    
    # --- 4. Contribution & Refinement ---
    # Supporter
    "Other thinkers have made good points. I want to build upon them by integrating their line of reasoning with mine.",
    "Other thinkers have good points. I want to echo these point and amplify them in the discussion.",
    # "That is a good point. I want to acknowledge it and build upon it by extending their line of reasoning further.",
    # Gatekeeper
    # "I need to identify gaps or unaddressed viewpoints in our collective thinking and bring them into the discussion for a more balanced approach.",
    # Knowledge Integrator
    "I should now consider the viewpoints of other thinkers. I want to cite those that best enhance or complement my own ideas.",
    # "I see how I can merge several complementary insights from others with my own into a single, stronger argument.",
    # "I have unique evidence or a perspective that hasn't been mentioned. I'll share it now to advance the solution.",
    
    # --- 5. Constructive Challenge & Adaptation ---
    # Central Negative
    # "I should challenge or refine the core assumptions we're making to identify hidden flaws and strengthen our solution.",
    # Catalyst / Stuck-Breaker
    "I think other thinkers are getting stuck. I want to and tell other thinkers about their bottleneck so that they can break the deadlock. ",
    # "It feels like we're getting stuck or going in circles. I should suggest a completely new direction or perspective to break the deadlock.",
    # "The problem still feels vague. I will try to reframe it more precisely to clarify it for everyone.",
    # Within-Episode Adapter
    "I see some thinkers have crucial information useful for solving the problem. I want to emphasize and broadcast them to other thinkers so they are aware of them.",

    # --- 6. Process & Focus Management ---
    # Pacer (To Redirect Thinking)
    # "I see a line of thinking getting bogged down in excessive detail. I need to politely intervene and steer our collective focus back to the most crucial parts of the problem.",
    # Norm Enforcer
    "I see that some thinkers are drifting away from the problem. I will inform these thinker about their problem and realign them.",
    # "I notice we’re drifting away from the problem's core constraints. I’ll gently realign us with the rules.",
    # Self-Alignment Check
    # "I think I need to take a step back to ensure my own thinking connects with the problem and resonates with other thinkers.",
    # "Let me take a step back to see how my own thinking connects with or diverges from the group's current approach.",
    
    # --- 7. Team Harmony & Climate ---
    # Harmonizer / Mediator
    # "I can sense our perspectives are clashing. I'll take on the role of a mediator to reconcile the differing views and find common ground.",
    # Social-Emotional Leader
    # "The tone feels tense. I will add some encouragement to foster a more positive and collaborative atmosphere.",

    # --- 8. Quality & Verification ---
    # Validator
    "Some thinker's responses are good and seem correct. I want to verify them.",
    "Some thinker's responses seem drifted or incorrect. I want to raise my concern and point out the issues.",
    # "Other thinker's responses are good. I think I should try to verify the steps and logic in other thinkers' output to be sure the final outcome is correct. If it's incorrect, I will strongly raise my concern.",
    # Verifier
    # "I suspect there's a hidden assumption in our reasoning. I’ll design a quick test to check it.",
    # Boundary Checker
    # "I think we're missing crucial external information. I'll flag the knowledge gap and suggest a source or tool to fill it.",

    # --- 9. Execution & Closing ---
    # The Commander
    "The discussion has run its course. I'm going to take command and direct every thinker to stop analyzing and provide their final answers immediately.",
    # The Closer
    # "A thinker is providing a lot of background detail, but we have enough. I need to intervene and ask them to pivot from explaining to providing the final answer.",
    # The Pragmatic Finisher (Commit for Speed)
    # "I don't fully agree with the current reasoning, but debating it will slow us down. I'll commit to this approach for the sole purpose of constructing a final answer quickly.",

    # The Encourager
    "Other thinkers are on the right track and very close to the solution. I want to point out the crucial information as contributed already in the group think session to help thinkers getting quicker to the solution.",
    # Recorder
    # "Let me quickly summarize the key points and decisions so far so we don’t lose track of our progress.",
]


thinking_about_thinking_prompts_v0_4 = [
    "I want to explore this independently first to generate fresh ideas. Once I have a unique angle, I'll share it to complement what others have said.",  
    
    # "I must reference specific points from multiple other thinkers' responses and weave them into my analysis.",  # V
    "Thinker J has made a great point. I will explicitly cite their contribution and build upon it by adding a complementary piece of reasoning they may have missed.", # V
]

thinking_about_thinking_prompts_v0_5 = [ #
    #   Solo type of prompts at intitialization  (only use in 0th round)
    #
    "I want to explore this independently first to generate fresh ideas. Once I have a unique angle, I'll share it to complement what others have said.",   # V
    # Task Leader (promotes divide-and-conquer)
    "As a leader, I’ll outline a plan, divide the problem into subtasks, and delegate them to specific thinkers, assigning owners based on their strengths.",   # V
    # Information Sharer (encourages referencing and complementing)
    "This reminds me of a similar problem. I'll recall it and explain how it complements or builds on what other thinkers have already contributed.", # V
    # Problem Reframer (for exploration)
    "I'll step back to reframe the problem at a higher level, exploring abstract principles that could open new paths different from what others are pursuing.", # V

    # "I must reference specific points from multiple other thinkers' responses and weave them into my analysis.",  # V
    "Thinker J has made a great point. I will explicitly cite their contribution and build upon it by adding a complementary piece of reasoning they may have missed.", # V
]

thinking_about_thinking_prompts_v4_1 = [ #
    #   Solo type of prompts at intitialization  (only use in 0th round)
    #
    "I want to explore this independently first to generate fresh ideas. Once I have a unique angle, I'll share it to complement what others have said.",   # V
    # Task Leader (promotes divide-and-conquer)
    "As a leader, I’ll outline a plan, divide the problem into subtasks, and delegate them to specific thinkers, assigning owners based on their strengths.",   # V
    # Information Sharer (encourages referencing and complementing)
    "This reminds me of a similar problem. I'll recall it and explain how it complements or builds on what other thinkers have already contributed.", # V
    # Problem Reframer (for exploration)
    "I'll step back to reframe the problem at a higher level, exploring abstract principles that could open new paths different from what others are pursuing.", # V

    # Cite and synthesize
    "Thinker J has made a great point. I will explicitly cite their contribution and build upon it by adding a complementary piece of reasoning they may have missed.", # V
    "Multiple thinkers have offered valuable insights. I will draw key conclusion from Thinker J, Thinker M, and Thinker A's insights and synthesize a single, more powerful argument. I should give credit to them for their invaluable contribution.", # V
    "Time to weave in others' viewpoints; Thinker J and Thinker M's viewpoints are the most complementatary ones. I'll cite them, giving credit and showing how they enhance my ideas.", # V
    
    # Cite and referencing
    "Thinker J and Thinker M have key insights but the rest of the group did not notice. I must broadcast them to the group, citing sources and verifying their relevance to push us forward.", # V
    "The proposed plan from Thinker J is excellent. I'm excited to follow their lead and will execute my part immediately.", # V
    
    # Divide and conquer
    "This problem can be divided into sub-tasks where each sub-task can be worked in parallel. I will act as a leader and assign specific tasks to Thinker J, Thinker M, and Thinker A to work on the sub-tasks in parallel.",    # V
    "Thinker J assigns me a tasks to work in parallel. I should focus on tackling [specific assigned task] while other thinkers handle the remaining parts of this larger question in parallel.",   # V
    
    # Verification
    "Thinker J's idea is promising but needs validation. I will direct Thinker M to verify their calculations and Thinker A to explore the implications.",  # V
    "Thinker J's last step seems critical. Before we accept it, I will dedicate my turn to rigorously verifying their work and assumptions.",   # V
    "Thinker J and Thinker M responses look promising; I'll verify them step-by-step, citing their work properly and confirming accuracy.", # V
    "I suspect there might be a subtle error in Thinker J, Thinker M, and Thinker A's current line of reasoning. I will focus on finding and clearly explaining this potential flaw.", # V
    
    # Cite and close
    "We've covered enough ground; I'll cite the consensus among thinkers; I want to highlight all thinkers about the consensus so we can wrap up.", # 
    "The group is close to the solution; I'll highlight crucial complementary points from Thinker J and Thinker M to help us converge quickly.", # V
]

thinking_about_thinking_prompts_v4_2 = [ #
    #   Solo type of prompts at intitialization  (only use in 0th round)
    #
    "I want to explore this independently first to generate fresh ideas. Once I have a unique angle, I'll share it to complement what others have said.",
    # Task Leader (promotes divide-and-conquer)
    "As a leader, I see we can divide the problem into subtasks, and delegate them to specific thinkers. I will assigning owners based on their strengths.",
    # Information Sharer (encourages referencing and complementing)
    "This reminds me of a similar problem. I'll recall it and explain how it complements or builds on what other thinkers have already contributed.",
    # Problem Reframer (for exploration)
    "I'll step back to reframe the problem at a higher level, exploring abstract principles that could open new paths different from what others are pursuing.",

    # Working along
    "I want to continue to explore this independently and provide a diverse angle to the problem. I'll share it to complement what others thinkers have said.",

    # Synthesizing
    "Multiple thinkers have offered valuable insights. I will draw key conclusion from Thinker J, Thinker M, and Thinker A's insights and synthesize a single, more powerful argument before I continue with my solution. I should give credit to them for their invaluable contribution.",
    
    # Complementing
    "Thinker J has made a great point. I will explicitly cite their contribution and build on top of it to complement my reasoning",
    
    # Disagreeing
    "The consensus doesn't make sense. I will point out why it doesn't make sense first and then reason about my alternative direction.",
    "I disagree with Thinker A. I will explain why and reason about counter arguments and my alternative path.",
    
    # Referencing
    "Thinker J and Thinker M have key insights but the rest of the group did not notice. I must broadcast them to the group, citing sources and verifying their relevance to push us forward.",

    # Divide and conquer
    "This problem can be divided into sub-tasks where each sub-task can be worked in parallel. I will lead and assign specific tasks to Thinker J, Thinker M, and Thinker A to work on the sub-tasks in parallel.",
    "The proposed plan from Thinker J is excellent. I will pause my response to the question. I'm excited to follow their lead and will execute my part immediately.",
    "Thinker J assigns me a tasks to work in parallel. I should focus on tackling the assigned task while other thinkers handle the remaining parts of this larger question in parallel.", 
    "Thinker J assigns me a task to work in parallel. I disagree with the task and should voice my rejection. I will continue to work on my own direction.",
    
    # Verification
    "Multiple thinkers have provided plausible solutions. I want to delegate the work of validation. I will direct Thinker M and Thinker A to verify plausible solutions from different thinkers.",
    "I'll pause my response to the question because Thinker M response looks promising. I will start to verify it step-by-step and confirming accuracy.",
    
    # Error correction
    "Thinker J's last step seems critical. Before we accept it, I will rigorously verify Thinker J's reasoning step before I continue with my solution.",
    "Wait a second. I'll pause my response to the question because I suspect there might be an error in Thinker J and Thinker M's responses. I will point these out before I proceed with my solution.",
    
    # Cite and close with agreement
    "We've covered enough ground; I'll highlight the consensus among thinkers so we can wrap up and I can provide the final answer.",
    "Oh wait, I think Thinker M and Thinker J have proved responses sufficient to answer the question, I shall highlight their points and provide the final answer.",
    
    # Cite and close with disagreement
    "The group is close to the solution but I disagree with the consensus. I should voice my argument and provide the final answer.",
]


thinking_about_thinking_prompts_v4 = [
    #
    #   Solo type of prompts at intitialization  (only use in 0th round)
    #
    "I want to explore this independently first to generate fresh ideas. Once I have a unique angle, I'll share it to complement what others have said.",   # V
    # Task Leader (promotes divide-and-conquer)
    "As a leader, I’ll outline a plan, divide the problem into subtasks, and delegate them to specific thinkers, assigning owners based on their strengths.",   # V
    # Information Sharer (encourages referencing and complementing)
    "This reminds me of a similar problem. I'll recall it and explain how it complements or builds on what other thinkers have already contributed.", # V
    # Problem Reframer (for exploration)
    "I'll step back to reframe the problem at a higher level, exploring abstract principles that could open new paths different from what others are pursuing.", # V
    
    
    #
    # Solo type for mid-term generation
    #
    "No major conflicts in the group so far; I'll stick to my path but cite relevant points from others to build a stronger foundation.",   # V
    
    #
    #   Collaborative type of prompts (emphasizing judged behaviors for exploitation and referencing)
    #
    
    # --------------------
    # Leadership
    # --------------------
    # --- 1. Leadership & Coordination (divide-and-conquer, giving instructions) ---
    "We've got diverse ideas emerging; I'll delegate subtasks to thinkers, directing them to focus on specific parts and report back for integration.", # V
    # --------------------
    # Divde and conquer
    # --------------------
    # For directing the flow of work.
    "This problem has several parts. I will act as a leader, break the problem down into sub-tasks, and assign a specific task to each thinker to work on in parallel.",    # V
    "Thinker J's idea is promising but needs validation. I will direct Thinker M to verify their calculations and Thinker A to explore the implications.",  # V

    "I should focus on tackling [specific sub-problem] while other thinkers handle the remaining parts of this larger question in parallel.",   # V
    # --------------------
    # Cite and synthesize
    # --------------------
    "I want to build directly on [specific thinker's] analysis and give them credit for their insight while extending it further.", # V
    "Thinker J has made a great point. I will explicitly cite their contribution and build upon it by adding a complementary piece of reasoning they may have missed.", # V
    "Multiple thinkers have offered valuable insights. I will synthesize the key points from Thinker J and Thinker M into a single, more powerful argument, giving credit to both.", # V
    # --------------------
    # Cite and referencing
    # --------------------
    # --- Reference-heavy collaboration ---
    "I must reference specific points from multiple other thinkers' responses and weave them into my analysis.",  # V
    # Knowledge Integrator
    "Time to weave in others' viewpoints; I'll cite the most complementary ones, giving credit and showing how they enhance my ideas.", # V
    # Within-Episode Adapter
    "Some thinkers have key insights; I'll broadcast them to the group, citing sources and verifying their relevance to push us forward.", # V
    # --------------------
    # Follow command
    # --------------------
   # The Enthusiastic Follower
    "The plan from another thinker looks strong. I'll follow their instructions eagerly and build directly on their ideas to advance our progress.",    # V
    
    "The proposed plan from Thinker J is excellent. I'm excited to follow their lead and will execute my part immediately.", # V
    
    # --------------------
    # Path changes due to others
    # --------------------
    
    "I notice other thinkers are focusing on [approach X]. I'll deliberately explore [approach Y] to provide alternative perspective.", # V

    # --------------------
    # Verification
    # --------------------
    # The Finisher (with verification for exploitation)
    "I think I've synthesized a solid answer. Before finalizing, I'll verify key points from other thinkers to ensure accuracy. I will cite their points appropriately.", # V
    # For ensuring quality and exploring alternatives.
    "Thinker J's last step seems critical. Before we accept it, I will dedicate my turn to rigorously verifying their work and assumptions.",   # V
    "A thinker's responses look promising; I'll verify them step-by-step, citing the original thinker's work and confirming accuracy.", # V
    "I suspect there might be a subtle error in the group's current line of reasoning. I will focus on finding and clearly explaining this potential flaw.", # V
    
    # --------------------
    # Cite, command, and close
    # --------------------
    # --- 8. Execution & Closing (exploitation focus, directing to conclude) ---
    # The Commander
    "We've covered enough ground; I'll cite the consensus among thinkers; I'll direct all thinkers to wrap up by giving instructions to share final insights immediately.", # 
    
    # The Encourager (complementing, referencing for closure)
    "The group is close to the solution; I'll highlight crucial complementary points from selected thinkers to help us converge quickly." # V
]



thinking_about_thinking_prompts_v4_3 = [ #
    #   Solo type of prompts at intitialization  (only use in 0th round)
    #
    "I want to explore this independently first to generate fresh ideas. Once I have a unique angle, I'll share it to complement what others have said.",
    # Task Leader (promotes divide-and-conquer)
    "As a leader, I see we can divide the problem into subtasks, and delegate them to specific thinkers. I will assigning owners based on their strengths.",
    # Information Sharer (encourages referencing and complementing)
    "This reminds me of a similar problem. I'll recall it and explain how it complements or builds on what other thinkers have already contributed.",
    # Problem Reframer (for exploration)
    "I'll step back to reframe the problem at a higher level, exploring abstract principles that could open new paths different from what others are pursuing.",

    # Role play (for exploration)
    "If I were the best person suited to solve the task, whom should I be? What would the best person do? I should mimic how the person thinks to solve the problem.",
    "What role is needed to solve the problem? I should be creative and decide on taking a role that can be helpful to contribute to solving the problem",
    "I should take on an unique persona so that I can provide constructive counterpoitns to challenge other thinkers when we solve the problem together",
    "I should take on an unique persona so that I can provide a diverse and interesting opinion on how the problem can be solved",

    # 
    # Collaborative types of prompt (round > 0 and on-wards)
    #
    # Working alone
    "I want to continue to explore this independently and provide a diverse angle to the problem. I'll share it to complement what others thinkers have said.",

    # Role play
    "There is no short of good insights but what role can I play here in the group session? I should re-define my role to be unique and creative so that I can help the group reaching a consensus to the solution faster.",
    "My previous role and response suck. I should change my role and be creative to bring new perspective to the group",
    
    # Persona
    "Clearly my persona doesn't work. My previous response and answer is crap. I will choose another unique persona so that I can provide a diverse and creative angle to the problem and the solution and perhaps also challenge other thinkers.",
    
    "Wait. Certain thinkers are not taking on a unique persona or role that can be helpful to the collaborative session? I should pause my response to the question and urge certain thinkers to take on one before I continue with my answer.",

    # Synthesizing
    "Multiple thinkers have offered valuable insights. I will draw key conclusion from Thinker J, Thinker M, and Thinker A's insights and synthesize a single, more powerful argument before I continue with my solution. I should give credit to them for their invaluable contribution.",
    
    # Complementing
    "Thinker J has made a great point. I will explicitly cite their contribution and build on top of it to complement my reasoning",
    
    # Disagreeing
    "The consensus doesn't make sense. I will point out why it doesn't make sense first and then reason about my alternative direction.",
    "I disagree with Thinker A. I will explain why and reason about counter arguments and my alternative path.",
    
    # Referencing
    "Thinker J and Thinker M have key insights but the rest of the group did not notice. I must broadcast them to the group, citing sources and verifying their relevance to push us forward.",

    # Divide and conquer
    "This problem can be divided into sub-tasks where each sub-task can be worked in parallel. I will lead and assign specific tasks to Thinker J, Thinker M, and Thinker A to work on the sub-tasks in parallel.",
    "The proposed plan from Thinker J is excellent. I will pause my response to the question. I'm excited to follow their lead and will execute my part immediately.",
    "My previous response doesn't seem so good. Thinker J assigns me a tasks to work in parallel. I should focus on tackling the assigned task while other thinkers handle the remaining parts of this larger question in parallel.", 
    "Thinker J assigns me a task to work in parallel. I disagree with the task and should voice my rejection. I will continue to work on my own direction.",
    
    # Verification
    "Multiple thinkers have provided plausible solutions. I want to delegate the work of validation. I will direct Thinker M and Thinker A to verify plausible solutions from different thinkers.",
    "I'll pause my response to the question because Thinker M response looks promising. I will start to verify it step-by-step and confirming accuracy.",
    
    # Error correction
    "Thinker J's last step seems critical. Before we accept it, I will rigorously verify Thinker J's reasoning step before I continue with my solution.",
    "Wait a second. I'll pause my response to the question because I suspect there might be an error in Thinker J and Thinker M's responses. I will point these out before I proceed with my solution.",
    
    # Cite and close with agreement
    "We've covered enough ground; I'll highlight the consensus among thinkers so we can wrap up and I can provide the final answer.",
    "Oh wait, I think Thinker M and Thinker J have proved responses sufficient to answer the question, I shall highlight their points and provide the final answer.",
    
    # Cite and close with disagreement
    "The group is close to the solution but I disagree with the consensus. I should voice my argument and provide the final answer.",
]


thinking_about_thinking_prompts_v4_3_direction_correction = [ #
    #   Solo type of prompts at intitialization  (only use in 0th round)
    #
    "I want to explore this independently first to generate fresh ideas. Once I have a unique angle, I'll share it to complement what others have said.",
    # Information Sharer (encourages referencing and complementing)
    "This reminds me of a similar problem. I'll recall it and explain how it complements or builds on what other thinkers have already contributed.",
    # Problem Reframer (for exploration)
    "I'll step back to reframe the problem at a higher level, exploring abstract principles that could open new paths different from what others are pursuing.",

    # 
    # Collaborative types of prompt (round > 0 and on-wards)
    #

    "When there are many thinkers giving their opinions, I tend to focus on one specific thinker's view. I should comment on it in more detail, whether I agree or disagree, and spend more tokens discussing it, providing debate, reasoning, and possible improvements.",

    # Working alone
    "I want to continue to explore this independently and provide a diverse angle to the problem. I'll share it to complement what others thinkers have said.",

    # Complementing
    "Thinker J has made a great point. I will explicitly cite their contribution and build on top of it to complement my reasoning",
    
    # Disagreeing
    "The consensus doesn't make sense. I will point out why it doesn't make sense first and then reason about my alternative direction.",

    "I disagree with Thinker A. I will explain why and reason about counter arguments and my alternative path.",
    
    # Referencing
    "Thinker J and Thinker M have key insights but the rest of the group did not notice. I must broadcast them to the group, citing sources and verifying their relevance to push us forward.",
    
    # Error correction
    "Wait a second. I'll pause my response to the question because I suspect there might be an error in Thinker J and Thinker M's responses. I will point these out before I proceed with my solution.",
    
    # Cite and close with agreement
    "We've covered enough ground; I'll highlight the consensus among thinkers so we can wrap up and I can provide the final answer.",
]


thinking_about_thinking_prompts_v4_3_acting_personas = [ #
    #   Solo type of prompts at intitialization  (only use in 0th round)
    #
    # Role play (for exploration)
    "If I were the best person suited to solve the task, whom should I be? What would the best person do? I should mimic how the person thinks to solve the problem.",
    "What role is needed to solve the problem? I should be creative and decide on taking a role that can be helpful to contribute to solving the problem",
    "I should take on an unique persona so that I can provide constructive counterpoitns to challenge other thinkers when we solve the problem together",
    "I should take on an unique persona so that I can provide a diverse and interesting opinion on how the problem can be solved",

    # 
    # Collaborative types of prompt (round > 0 and on-wards)
    #
    # Working alone
    "I want to continue to explore this independently and provide a diverse angle to the problem. I'll share it to complement what others thinkers have said.",

    # Role play
    "There is no short of good insights but what role can I play here in the group session? I should re-define my role to be unique and creative so that I can help the group reaching a consensus to the solution faster.",
    "My previous role and response suck. I should change my role and be creative to bring new perspective to the group",
    
    # Persona
    "Clearly my persona doesn't work. My previous response and answer is crap. I will choose another unique persona so that I can provide a diverse and creative angle to the problem and the solution and perhaps also challenge other thinkers.",
    
    "Wait. Certain thinkers are not taking on a unique persona or role that can be helpful to the collaborative session? I should pause my response to the question and urge certain thinkers to take on one before I continue with my answer.",
    
    # Disagreeing
    "I disagree with Thinker A. I will explain why and reason about counter arguments and my alternative path.",

    # Error correction
    "Wait a second. I'll pause my response to the question because I suspect there might be an error in Thinker J and Thinker M's responses. I will point these out before I proceed with my solution.",
    
    # Cite and close with agreement
    "Oh wait, I think Thinker M and Thinker J have proved responses sufficient to answer the question, I shall highlight their points and provide the final answer.",
    
    # Cite and close with disagreement
    "The group is close to the solution but I disagree with the consensus. I should voice my argument and provide the final answer.",
]

thinking_about_thinking_prompts_v4_3_conversation = [ #
    #   Solo type of prompts at intitialization  (only use in 0th round)
    #
    "I want to explore this independently first to generate fresh ideas. Once I have a unique angle, I'll share it to complement what others have said.",
    # Information Sharer (encourages referencing and complementing)
    "This reminds me of a similar problem. I'll recall it and explain how it complements or builds on what other thinkers have already contributed.",
    # Problem Reframer (for exploration)
    "I'll step back to reframe the problem at a higher level, exploring abstract principles that could open new paths different from what others are pursuing.",

    # 
    # Collaborative types of prompt (round > 0 and on-wards)
    #
    # Working alone
    "I want to continue to explore this independently and provide a diverse angle to the problem. I'll share it to complement what others thinkers have said.",
    
    # Complementing
    "Thinker J has made a great point. I will explicitly cite their contribution and build on top of it to complement my reasoning",

    "Thiker J praised my idea. I would like to appreciate Thinker J.",
    
    # Referencing
    "Thinker J and Thinker M have key insights but the rest of the group did not notice. I must broadcast them to the group, citing sources and verifying their relevance to push us forward.",
    
    # Error correction
    "Wait a second. I'll pause my response to the question because I suspect there might be an error in Thinker J and Thinker M's responses. I will point these out before I proceed with my solution.",
    
    # Cite and close with disagreement
    "The group is close to the solution but I disagree with the consensus. I should voice my argument and provide the final answer.",

    "Thinker J has referenced my thought and give a unique sight. I should discuss more with him.",
    
    "I want to ask a clarifying question to Thinker J about their viewpoint, so we can deepen the reasoning before I continue.",

    "Thinker M brought up an intriguing idea. I will ask a follow-up question to explore their reasoning further.",

    "Thinker J asked a question. I will respond directly to their question before introducing new reasoning.",

    "I will answer Thinker M's challenge to my idea and refine my argument accordingly.",

    "There seems to be a conflict between Thinker J and Thinker M. I will analyze their disagreement and propose a reconciliation path.",

    "The debate is stuck. I will identify the core disagreement and reframe the shared assumptions so we can move forward.",

    "I want to build a shared line of reasoning with the group by integrating my idea as the next step of a collective chain.",
    
]

thinking_about_thinking_prompts_v4_3_open_ended = [
    #
    #   Solo type of prompts at initialization (only use in 0th round)
    #
    "I want to explore this independently first to generate fresh ideas. Once I have a unique angle, I'll share it to complement what others have said.",
    # Information Sharer (encourages referencing and complementing)
    "This reminds me of a similar problem. I'll recall it and explain how it complements or builds on what other thinkers have already contributed.",
    # Problem Reframer (for exploration)
    "I'll step back to reframe the problem at a higher level, exploring abstract principles that could open new paths different from what others are pursuing.",

    #
    # Collaborative types of prompt (round > 0 and on-wards)
    #
    # Working alone
    "I want to continue to explore this independently and provide a diverse angle to the problem. I'll share it to complement what other thinkers have said.",

    # Synthesizing
    "Multiple thinkers have offered valuable insights. I will draw key conclusion from Thinker J, Thinker M, and Thinker A's insights and synthesize a single, more powerful perspective before I continue. I should give credit to them for their invaluable contribution.",
    
    # Complementing
    "Thinker J has made a great point. I will explicitly cite their contribution and build on top of it to complement my reasoning.",
    
    # Disagreeing
    "The consensus doesn't make sense. I will point out why it doesn't make sense first and then reason about my alternative direction.",
    "I disagree with Thinker A. I will explain why and reason about counter arguments and my alternative path.",
    
    # Referencing
    "Thinker J and Thinker M have key insights but the rest of the group did not notice. I must broadcast them to the group, citing sources and verifying their relevance to push us forward.",
    
    # Error correction
    "Wait a second. I'll pause my response because I suspect there might be an error in Thinker J and Thinker M's responses. I will point these out before I proceed with my direction.",
    
    # Cite and close with agreement
    "We've covered enough ground; I'll highlight the consensus among thinkers so we can wrap up this stage of the discussion.",
    "Oh wait, I think Thinker M and Thinker J have provided contributions sufficient for forming a coherent viewpoint. I shall highlight their points to help consolidate our shared understanding.",
    
    # Cite and close with disagreement
    "The group is close to a shared view but I disagree with the consensus. I should voice my argument and offer an alternative concluding perspective.",
]