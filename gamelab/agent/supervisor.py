"""The Supervisor: runs an activity (a hunting command's body, the simulator's hunt, a hunt session's segment, a park)
and handles how it ends, in one place (`_after`). It runs one activity and returns (`run_once`: the dev commands of
gamelab.__main__, and the simulator's scenarios and harness), a hunt session from its start to its end (`run_session`),
and, as the agent, everything in turn for as long as the agent runs (`loop`), in place of behavior.retreat's on_alarm,
by the user's decisions of 2026-11-16 (1: on the Lie Detector she retreats while its countdown runs, and nothing past
it; 4: a stop sends its alert, then finds her safety, then stops), in this order:
- the Lie Detector alarm first: on client.LieDetectorAlarm (with the refusal's payload if it carried one), or with the
  alarm up (`ports.alarm.info()`) whatever stop ended the activity (a HuntStop; in a session, its segment's time up or
  failure too, but for the game gone: `_segment`; anything else run_once's activity raises or returns gets none), her
  retreat is the Lie Detector's
  (behavior.retreat.retreat_to_safety by lie_detector_terms: her window as the player has it, by the form seen first,
  from the refusal's payload, else the alarm file's, polled for half a second at most: lie_detector_window); with no
  window known, none left or its test on screen, or a test seen in its cycle after the warning it was first seen as
  (the alarm's record's forms: `_lie_detector_next`), she stays and nothing is sent, the log saying which;
- on a stop (behavior.safety.HuntStop: the safety stop, out of darts or MP, a key check's or the stat window's stop, a
  stop asked for): the stop in capitals in the log ("<label>: <stop>. The hunt ends: <ends>") and its telemetry event,
  then whoever is at the PC paged at once, before her retreat (through the ports' notifier, on a thread of its own: the
  page never holds up her moves; its text says she's going to a safe place; none for a stop asked for, whose page()
  is None), then her retreat from it by its terms
  (behavior.retreat.why_of: a park's for a stop asked for) unless it's for later (the game away), and for a stop that
  keeps the rolling recording its last minutes kept after her retreat (control.alarm.keep_recent), the log saying where;
- what goes wrong in her retreat is logged ("retreat: failed (...)") and hides neither;
- how her retreat came out (behavior.retreat.Outcome, with its wall time and for whom) is `last_outcome`, and a park
  is wanted (`wanted_park`: WantedPark, for the guard) if she isn't there; `on_outcome` is told it too, when given.
  It writes no file (gamelab.__main__'s dev commands and the simulator's hunts give no `on_outcome`: lab/parked.json
  and the guard's note went in S1);
then the pages are flushed (FLUSH_S at most) and the alarm or the stop goes on, raised again: gamelab.__main__'s
handlers and exit codes as before. What came of it (Done: her retreat, the recording kept, the end) is
`supervisor.done`, set before it's raised again. Anything else an activity raises goes on untouched, nothing done.

A hunt session (agent.session.HuntSession: `ctl hunt`'s, the simulator's) it drives from its start to its end
(`run_session`), synchronously, on the thread that calls it: its stack built at its start and afresh at each resume
(a Lie Detector that stops its start's build is one during the hunt, the owner's answer 3 of 2026-11-22: her retreat
where one can be made, the wait, and at a clear a resume would take its start built again from scratch), segment
after segment, each segment's end typed (agent.session.SegmentEnd) and through the same end handler,
`_after`, her retreats and park there ended at her next look by the session's cancel once it's set (from any thread),
and a park or a stop's retreat there once the Lie Detector's alarm is up too, her retreat from it following at once
with what's left of her window (the player takes their plans all through it: they'd go on for their own place): its
time up parks her (PARK, a segment's parks_at_end) and ends it; a stop ends it (a safety stop with no resume:
decision 4); the Lie Detector halts it, the alarm looked at every TICK_S on the ports' clock until it clears, the
Truth Booth is seen in its cycle, it's left unanswered for the policy's alarm_wait_s or a stop is asked; cleared with
the session resumable, it resumes RESUME_SETTLE_S later (decision 2) and once its pass dialog is seen gone (below), its
stack built afresh on its perception client and eyes first, nothing sent (the owner's answer 5 of 2026-11-19: nothing
she perceived before the Lie Detector is kept), else it ends with no park of its own, the park wanted left to the
guard (`wanted_park`; none after the Truth
Booth, the alarm unanswered or the game gone: she may not be where she was). The alarm wins over a time up and a
failure too, not over the game gone. Three ends skip the end handler: a failure (Over.ERROR; the game gone,
Over.GAME_GONE: no park), raised again as it came, a hard stop (the session's Stop asked `now`: Over.STOPPED, nothing
more sent, whatever else ended the segment), and a hunt taken over (the owner's answer 2 of 2026-11-19: the game sent
behind its policy's focus_losses times within focus_loss_window_s while a segment ran, told by the agent's desktop
thread, `foreground`: FrontWatch; Over.TAKEN_OVER whatever else ended the segment, the hard stop aside: no retreat, no
park, none wanted after it, no resume, paged; and so with those of its resume's wait after a Lie Detector counted, from
the agent's own bring-forward to look at the pass dialog on, `_taken_waiting`: the call stated to the owner with run
J's hand-off, (ii)). While a segment runs, and while a start the Lie Detector stopped is
built again (`_start_again`), no plan asks the player for the game's focus, and her looks bring it back, a minimized
game too (her start's restore, its whole frames and its size fix's Alt+Enter likewise), only once nobody has used the
keyboard or mouse for FRONT_QUIET_S (the agent's gate, `front_refused`, which its loop sets for the whole process:
window.front_refused), and nothing of the process brings it forward once the session's stop has nothing more of the
agent's own sent for it (a held or a hard stop); a resume waits for the game in front, or for that much quiet
(`_resume_waits`).

The agent (`loop`, on its controller thread, ticking every TICK_S until `shutdown`): its states (agent.states) are
WAITING (the game window gone or minimized, the desktop locked, her idle hunter not built yet; a `ctl stop` or `ctl
park` posted during the window fix's Alt+Enter-twice try ends that try at its next check, if one is left,
`command_waiting`, and is taken in WAITING, her failed idle build not tried again before it, `_idle_hunter`; one posted
during her pet's try, which runs IDLE, ends it so and is taken IDLE), IDLE, HUNTING (a session, run by run_session:
RETREATING, PARKING and HALTED inside it too; the game away, her hunt stands still in its segment, its status "waiting
for the game" (owner question 44), and no game window for a minute ends it with no park), PARKING (a park of its own:
`ctl park`, `ctl stop` with no hunt running, the guard's `request_park`, after a failure),
RETREATING (from the Lie Detector with no hunt running) and HALTED (the Lie Detector, the Truth Booth, an error, or
stopped by hand). Each tick the alarm is read first, then the features drain (`drain()`: the care features' VitalsTap,
and the guard's look at her input for its check that someone plays her; neither sends anything: in every state,
halted too, and at every look at the alarm while a session waits on it), then one command (`post`, `submit`: Hunt,
Stop, Park, Guard, Status, Resume, and the agent process's HardStop), then the features tick (care features,
agent.care: `tick(now)`; only IDLE or WAITING, never with the alarm up, never halted, none once a hard stop is asked:
no guard's pass nor pet's food then, and one asked while they send stops what they send: `stopping`), then a park
asked for (none made but IDLE: told as blocked). Nothing that sends input runs HALTED, but the window fix in a Lie
Detector's pass dialog's wait whose look the client's size keeps from being made (`dialog_unseen`). Her idle hunter (her
parks', an idle retreat's) is built by `build(map)` once the game is there, on the map it watches between hunts
(`map_id`, else lab/settings.toml's as gamelab.settings.resolve_map finds it at its start; none: no idle hunter, IDLE
all the same, its status saying so and the guard blind), the agent's process's objects frozen for the garbage collector
after the first (gcstats.freeze), built again when a feature finds its eyes for another size than the client's
(`rebuild`), and tried again at once when a feature has set the client right (`build_soon`); a session's hunter takes
its place after it (its memory warm; its window fix and its hunt's stop dropped, a hunt's alone); each hunter dropped or
replaced has its perception client closed (`_let_go`). Every hunter the loop builds or takes has no Vitals of its own
and is handed to the features (`adopt`: the one Vitals fed at its looks, the one PetCare its pet's), a session's as each
of its stacks is built; how each retreat and park came out is told them too (`parked`). A session is made by
`session_for(policy)`, one at a time (a `ctl hunt` asked for while another hasn't started yet is refused, and one queued
behind it dropped as it starts: none starts after it's over, whatever ended it; one asked while a session parks her at
its end, its time up's park or a stop's retreat, is refused, that park never cancelled for it: SESSION_ENDING). Each
session has a number, its count among those run (the snapshot's last_hunt `n` at its end), which a hunt's reply that
leaves it standing carries (Reply.hunt), so `ctl hunt --wait` and `tour --loop` follow their own; a hunt not known as
running by its reply's time (REPLY_S) is withdrawn, never started after it (`_hunt_unanswered`). The Lie Detector's
alarm come up while she parks (a park of its own, a session's last; not one stopped by hand, though one a hunt asked for
cancelled is followed all the same) ends her park at her next look or plan and is followed by her retreat from it at
once, as from PARKING: no check of the game in front nor of her played by hand (she was being driven), then HALTED. None
of the agent's own starts once a test is seen in its cycle (its record's forms): the loop's idle retreat
(`_alarm_came`), hers right after a park or a stop's retreat the alarm ended, nor a session's from a segment it ended
(`_lie_detector_next`). A hunt asked for while the game was away starts only once the game is back with nothing in
between: any halt drops it, said, and a `ctl stop --quit` or `run --restart` posted withdraws it (none starts once one
is; once `run --restart` is, none the loop takes either). Its own decisions over the specs':
- No park of its own after a Lie Detector: cleared with no session to resume (or with one that can't resume, whose
  cycle is the agent's from there), a park is wanted (WantedPark "after the Lie Detector", by "lie detector") unless
  her retreat in that cycle got her there, for the guard to make or not by its mode and its check that she isn't
  played by hand (the person has just answered the test at the keyboard); not before RESUME_SETTLE_S after the
  clear, nor before a test never seen in the cycle may be over (owner question 36), nor before its pass dialog is seen
  gone (below).
- The Lie Detector's pass dialog ("You have successfully passed the Lie Detector Test"; the owner's answer 2 of
  2026-11-24's second round: "you can not move her if the 'successfully passed' dialog is still up"), as the perception
  service's looks have it (the ports' `dialog`: localization.service's look on its own frames at the game's own size,
  every state saying seen, not seen or not known, since when and when its last look was): no move of hers starts while
  it's seen up, nor once seen up till it's seen gone (the look not known since, the game sent behind, counting as up),
  at any time (`pass_dialog_up`: WAITING on it, DIALOG_LEFT, her idle hunter not built meanwhile: a `ctl stop` or `ctl
  park` leaves a park wanted for its close, a `ctl hunt` waits for it, `_once_back`; a hunt's start refused with it
  up, `_start_hunt`, and a hunt started on a look that wasn't known ended at her first look or glance that has it up,
  by that look's own frame first, her start's steps' among them, before anything is sent into it: `_dialog_check`,
  PassDialogUp; the guard's park
  held, agent.care.GuardFeature; her pet's food and its client's try, agent.care.PetFeature, held too while it isn't
  known with no look having had it not up since the agent's start, a Lie Detector's last alarm or a key player last
  down or held by a hard stop (one raises no alarm then: `_player_read`), `dialog_unsure`;
  and retreat_to_safety's own check, behavior.retreat._blocked, and before each plan, DialogUp, which holds her
  retreat from a new Lie Detector too: keys sent then go to the dialog, not her), a new agent's start with it left up
  among it; once the agent has
  brought the game to the front itself (a quit's, a look at the dialog after a Lie Detector: `_fronted_at`), not
  before a look since has it not up (`_dialog_after_front`, not known counting as up); and after a Lie Detector's
  clear, its settle over, none starts until it's seen gone (`_dialog_holds`: not seen on every look for DIALOG_GONE_S,
  none older than the agent's own last bring-forward, not known counting as up, fail closed; no game window as gone):
  HALTED on the Lie Detector meanwhile, its why saying the dialog is still up and that nothing moves her till it's
  closed (DIALOG_UP: the Violetta watcher clicks its OK about a minute after it showed, control.violetta_live, or the
  person closes it; or DIALOG_UNKNOWN), a `ctl park` or `ctl hunt` told so, no guard's pass as in any halt, a
  session's resume and her start built again after one at its start waiting the same within the session's bounds
  (`_halted`), its dialog not known for the game behind or minimized brought to the front by the agent itself to look
  once its looks might bring it back (`_resume_front`: not a move of hers, held to the gate's quiet rule all through
  its bring-forward, none with the desktop locked, nor at a client size the dialog isn't looked at and the window fix
  won't set right, `_kept_size`, HALTED's why saying so: the review of 8b5753a1), a `ctl stop` there told so, the
  cycle the agent's then
  (`_said_wait_stopped`, `_take_cycle`), a hard stop's `ctl resume` in that wait (the agent's own or a session's,
  `_own_cycle`) back to it (`_back_to_cycle`, `_settle`), the park after it wanted at its end as it would have been;
  the agent's own wait with nothing else waiting on it (no quit, restart or hunt's resume: a quit's and a restart's
  own look, `ctl stop --quit` below), its dialog not known for the game behind or minimized, has the agent bring the
  game to the front itself to look once nobody has used the keyboard or mouse for FRONT_QUIET_S, a minimized one
  restored, through the gate, none with the desktop locked (`_idle_front`: the owner's answer 1 of 2026-11-25), so
  the watcher's OK click lands with the game in front; IDLE_LOOKS tries a clear at most (a new clear's its own),
  FRONT_QUIET_S apart at the soonest, the game behind or minimized again before each, then paged once
  (DIALOG_PAGE_SPENT, or DIALOG_PAGE_TRIED at PASS_DIALOG_S where all were made by then) and left to the person, so it
  never keeps pulling the game over someone's work; HALTED's why and the dialog's page saying what that look does
  (IDLE_SPENT from the last on, whatever the game's view: `_idle_tried`), or that it doesn't and why where its gate
  refuses it for as long as that halt lasts (`_idle_never`: a takeover's front held, no word of the foreground's
  changes, the desktop locked till it's unlocked; `idle_yours`, `dialog_page_yours`: the review of 370c3621 found them
  promising it there, and the review of bfba7362 through a lock), or where the
  client is at a size the dialog isn't looked at and nothing of the agent's own sets right (the wrong resolution, a
  full screen client or one windowed at another size with the fix off or given up: no try made there, `_kept_size`,
  the review of a4df5fc1 and its fixes); still not seen gone PASS_DIALOG_S after the clear
  (the watcher's last look over), paged once (DIALOG_TITLE), the wait going on with nothing sent. The Lie Detector is
  over for her moves only then. The agent's wait holds nothing of the key player's: the watcher's late OK click is
  played through it, the alarm gone (the owner's answer 1 B of 2026-11-22). Its look not known with the game in
  front, not minimized (the service looks at the game's own 1366x768 alone: the client full screen, say), that wait,
  or WAITING on it seen up, would never end by itself, so the window fix ticks in it by its own rules and gate
  (`dialog_unseen`, `_quit_fix`: the game in front already, nobody playing her, its bound; the owner's decision of
  2026-11-19, the agent sets a wrong window size right itself), its Alt+Enter twice the one thing the agent sends
  HALTED, and the dialog is looked at once the client is set right (the audit of ded92acf found the agent halted for
  good, no guard's pass, no park after it and a hunt never resumed).
- `ctl stop` in every state: hunting, her hunt's stop asked and its plans cut (not with the alarm up), she parks;
  parking, her park ends where she is at her next look (its cancel), its plans cut and the guard stood down
  (`on_stood_down`; the park after a hunt that failed so too: no halt, no page); retreating from the Lie Detector, her
  retreat ends at her next look (nothing cut) and a session's over with no resume; idle, she parks now; waiting, a park
  wanted once the game's back; halted, nothing moves her. A hunt asked for while the game was away is withdrawn by a
  `ctl stop` or a `ctl park` (said in its reply). A park a stop's or a park's reply leaves wanted (idle, waiting or
  hunting; not one cut short by hand, by a hunt asked or by a hard stop, which leaves none) is said to be the guard's,
  or with the guard off or on alert only that nothing parks her (`_wanted`, `_said_parked`).
- `ctl stop --quit` (Stop's `quit`) parks her before the agent ends whenever she can be parked (the owner's answer 2
  of 2026-11-22), but where the guard knows she's parked already (the owner's answer 1 of 2026-11-24's second round):
  idle or waiting, this agent's last park or stop's retreat got her onto a safe place by its rule
  (agent.care.GuardFeature.known_parked, failing closed: none of an agent's before it, none since a hunt's start nor a
  Lie Detector, nobody playing her since by its looks at her input all along since then, no input of anyone's seen
  since with the game in front at that look or the one before, the switch to a console by hand among it, Windows
  telling it, the PC's clock not set back, its passes made and not failing, no touch of hers counted by them and her
  HP not 0, the guard not off, no park wanted, its or the agent's, no plan of the player's since, the same game; never
  halted, an error's halt among it, where it makes no pass; the Lie Detector's alarm down and read, no hard stop),
  it's answered at once, parked where her last park left her (KNOWN_PARKED), ok, with no park of its own, none kept,
  nobody paged (`_known_parked`, `_quit_known`). Else it waits for nobody's click, nor, with the game behind or
  minimized as it's taken or sent there in its wait, for any quiet (the owner's answer 3 of 2026-11-25: "the game
  should be switched to the top immediately and execute park"): the agent brings the game to the front itself at
  once, a minimized one restored (`_quit_front`, the window port's `bring_forward`, through its gate: `front_refused`,
  at once all through it, `_fronting`: Windows telling the foreground's changes, where it is known, a key player up;
  never with the alarm up, after a hard stop or with lab/STOP there, with a takeover's front held, with the desktop
  locked or that not known, by a plan's focus, QUIT_HOLDS), and she parks at once, a look at the pass dialog since
  having it not up (`_dialog_after_front`, `_brought`), then the agent ends; but at the wrong resolution (the client
  windowed at 1920x1080, or at another size than the game's native 1366x768 that Alt+Enter twice came back to, set in
  the game's options: `_wrong_resolution`, the owner's answer of 2026-12-01) answered at once, not parked, in its
  words, nothing of the agent's own setting it right and nothing that needs her eyes running there (`_quit_wrong`; in
  a hunt, her hunt's stop at its first look there, `_quit_hunt`), the park kept for the next start or passed on, but
  never with the Lie Detector's alarm or a hard stop come in that tick (waited out first, or the hard stop's: the
  review of f4c8b0b8 found the agent ended with the alarm up there); and not at a client size the dialog isn't looked
  at and the window fix won't set right (`_kept_size`: full screen or windowed at another size with it off or given
  up), where no look follows that bring-forward: nothing of the agent's own brought forward
  there (set back and brought there by someone, she parks by the quiet rule below, QUIT_SIZE; waiting on her idle
  build failing at that very size, once that's over, QUIT_SIZE_WAITS: the audit of S1J and the review of 8b5753a1),
  a minimized game whose size isn't known yet restored once, its size read then, none after, and her park
  after that waits for a look that can't come there (FRONT_UNSEEN, `_park_held`: the review of 994b93f8); and at a
  start after the agent before ended with that dialog not seen gone (at a quit's or a restart's bound, parked or not,
  or halted on a Lie Detector whose cycle wasn't over, its own or a hunt's wait's: `_kept_unseen`, the crash marker's
  `dialog` apart from any park, read on the game's same process whatever the map, marker.unseen; the review of
  8b5753a1, and the audit of run J, which found it kept inside a kept park alone), every park of hers waits for a look
  since that start that has it not up (`park_unseen`: the quit's, a `ctl park`'s, a `ctl stop`'s and the guard's
  alike, whatever park is wanted since; the review of 994b93f8); with the game in front already, not by
  the agent's own bring-forward (a quit from a script or a remote shell, someone maybe playing at it: the owner's
  answer (b) of 2026-11-24's third round, kept where answer 3 doesn't reach), or touched since it (someone's input seen
  after it, her park held up meanwhile by her idle build, the pass dialog or the desktop's lock, say), or with its
  bring-forward not taken for its own (the game not known out of the front as it began, or someone's input in it, from
  its start, before its reads, on, GetTickCount's steps leaning toward someone: FRONT_NOT_KNOWN, INPUT_IN_IT,
  `_someone_since`), she parks once nobody has used the keyboard or mouse
  for FRONT_QUIET_S (someone's last input as its watch has seen it, Windows' last input sampled every tick from its
  taking, `_Quiet`, `_quiet_why`; not known: someone is; the window fix's own Alt+Enter in its wait the agent's), and
  while input goes on it waits; QUIT_WAIT_S at most from the quit's taking either way (no bring-forward begun past it;
  one whose wait, Windows' foreground lock's, straddles its end brings her park at the next tick, never an answer in
  its own). Hunting, as `ctl stop`, then the same (`_quit_hunt`: her hunt's stop parks her at its next look with the
  game in front; with it behind, the agent brings it there at once, and past QUIT_WAIT_S her stop ends with no
  retreat; asked as her stack is built, its start brings the game forward as a hunt's start does, and she parks at its
  first look); parking or retreating, that goes on to its end, neither stopped nor cut; idle or waiting
  (`_quit_tick`: a park wanted meanwhile; no command taken, no feature ticked but the window fix by its own rules and
  gate, which may set a wrong client size right with the game in front, `_quit_fix`: no try begun once that wait is
  over, and one ended at its gate's next check by a stop or a park waiting with the quit, none after it,
  `command_waiting`; a stop or a park posted waits with it, its reply the quit's, told so at once while it waits out a
  Lie Detector, and so past its own wait, `_with_quit`; a hunt is refused, and a plain `ctl stop` stops the park it
  makes, or her retreat from the Lie Detector come meanwhile, where she is, as it stops any; waiting on her idle
  hunter's failed build, tried again meanwhile, or on the desktop locked, she parks once that's over too), she parks
  by that rule, or with none to be made none (no idle hunter; no game window; a hard stop, HALTED(STOPPED); her park
  failing; the agent's other ends); halted on the Truth Booth or by a hard stop, none (`_halted_quit`); halted on an
  error, out of it as `ctl park` takes her out of it, then the same. Its reply and lab/agent.log say why she isn't
  parked yet (`_quit_note`) and at its end (`_quit_not_front`: the keyboard or mouse in use all through it,
  KEPT_IN_USE; with the game in front, whether it was in use not told, UNTOLD_IN_FRONT; the game not brought to the
  front and why; the game sent behind again each time the agent brought it there, SENT_BEHIND; or what else it waited
  on); `ctl status` what it waits on (`_quit_status`: her hunt's stop's rule while she hunts, QUIT_HUNT_PARKS). The Lie
  Detector come in
  it (its wait, a try of the window fix's or a bring-forward's wait in it, the park or retreat it lets run or makes,
  her hunt's stop's wait under it), or up as it's taken, its clear's settle among it, is waited out (the
  owner's answer 1 of 2026-11-24: `_quit_waits_out`, `_lie_holds`): the agent and its key player stay up (the alarm,
  the recording, her retreat where one is made, every input stopping at the countdown's end or once a test shows, the
  pages, as with no quit asked), said in lab/agent.log and HALTED's why (`ctl status`: QUIT_WAITS_OUT, what's asked of
  whoever is at the PC: answer the test, close its pass dialog or leave it for the agent's click, then hands off for
  FRONT_QUIET_S); at its clear, once the settle a resume would wait is over and its pass dialog is seen gone, the Lie
  Detector over for her moves (`_cleared`, `_quit_lie_over`; its alarm gone before the agent halted on it, as at a
  clear of its own, `_lie_gone`), answered parked where her retreat or park in that cycle got her there and nobody's
  input is seen since the dialog was last seen up in that cycle, wherever that falls, the alarm up too, its close
  among it but for the agent's own click (or, it not seen up in that cycle, since its test's end: `_unmoved_since`;
  else a park wanted after it, as where her retreat fell short, the reviews of 126edf74, cf1c4bfc and 27904200), not
  parked
  with no park after it (a session left unanswered or taken over: said), each of those too only once the dialog is
  seen gone (the agent's end would lose the watcher's OK click with its perception service: the audit of ded92acf
  found it answered at the settle's end, the dialog left up), else its wait starts again, QUIT_WAIT_S from
  then, the dialog's close, her park by the quiet rule whoever brought the game forward (`after`: the owner's option B
  of 2026-11-24's second round, kept, the owner's answer 3 of 2026-11-25 not reaching it, but for the game behind,
  brought forward at once: she parks only once
  nobody has used the keyboard or mouse for FRONT_QUIET_S, the agent's own Lie Detector clicks not counted, `_Quiet`:
  each input its watch saw told once, oldest first, someone's unless it's one of a click's, its pointer's trail, its
  press and release, within CLICK_S before its release, no later than the line the key player's log has of it was
  written, from the wait's start on, with nobody's input in the FRONT_QUIET_S before it, and fitting that click's own
  events (`_Quiet._fits`: an input that fits none, a touch between its trail's end and its press with a look between
  them that saw the pointer still, say, has every input of it someone's, the review of 126edf74; Windows' last input
  looked at every QUIET_LOOK_S while such a click may be played, halted on the Lie Detector, `_nap`, so one within
  TRAIL_GAP_S and a look's interval of the trail's end, or within a look's interval after the release by its line's
  write, or within STEP_S of where the press falls or HOLD_S after the release, is taken for the click all the same,
  the reviews of cf1c4bfc and 27904200, the audit of run J having found a quarter of a second of the first two with
  the looks every TICK_S alone); not known, someone's; and
  only with the dialog not seen up, WAITING on it otherwise); its dialog not known for the game behind or minimized,
  the agent brings the game to the front itself to look at once (`_quit_front`'s `look`: not a move of hers; none at
  a client size the dialog isn't looked at and the window fix won't set right, `_kept_size`, where no look can follow,
  said: the audit of S1J; a minimized game whose size isn't known yet restored once, its size read then, none after:
  the review of 994b93f8), the dialog seen gone by looks since, and with the game in front at another size the window
  fix sets the client right (`_quit_fix`); its dialog not seen gone PASS_DIALOG_S after the clear, or QUIT_WAIT_S after
  the quit's taking where that's later (one taken late in the dialog's wait has its own, to have it seen gone or
  closed: `_dialog_bound`), it's answered then, the dialog's words in its reply: as above where no park comes after
  the cycle, else not parked, the dialog's words its why, the park wanted after it kept for the next start, her
  retreat there with someone's input since the dialog's last sighting among it, with its dialog not seen gone said;
  and, parked or not, that dialog not seen gone kept for the next start apart from any park (`_park_unseen`, the crash
  marker's `dialog`: the next start holds every park of hers till a look has the dialog not up, `park_unseen`; the
  audit of S1J found it made blind to the dialog where her retreat fell short, and none kept where it got her there,
  the review of 27904200's UNMOVED_UNKEPT, and the audit of run J none at all with no park kept); then the agent's
  end. A
  halt that won't clear by itself ends it with no park: the
  Truth Booth, a hard stop, no key player up to clear the alarm (NO_CLEARER), its alarm still up QUIT_LIE_S after its
  sighting (RAN_ON). A park or retreat made or let run for it (its own, one running as it came, her hunt's stop's, the
  park after a hunt that failed in that stop's wait) that comes out short for the game not in front (blocked by it,
  its plans refused or its looks lost with the game behind; not one a stop, the alarm or the agent's end ended) goes
  back into that wait, QUIT_WAIT_S from the quit's taking (`_quit_after`, `_quit_again`), the agent bringing the game
  back at once and her park at once again (whoever keeps sending it behind has the quit end not parked at its bound).
  Its reply says how she came out (`_quit_answer`): not parked, plainly so (why; where she is: where she
  was, or where the park or retreat made for it left her; and that nothing watches her until the agent starts again,
  no park of the guard's promised, or with the Lie Detector's alarm up as the agent ends, until it runs again with
  that alarm cleared: it stays up and the next start halts on it till `clear-alarm`, watching nothing meanwhile,
  ALARM_STAYS, in its reply, its log line and its page), paged as the agent's own pages go ([alerts] guard; the
  agent's shutdown waits for it: agent.main); no game running (no game window), nothing to park, said, nobody paged
  (the alarm's words in its reply and log line too); from then on nothing more of the agent's own starts or is sent
  (`stopping`: `_quit_said`) until its end, which agent.main asks once the reply is in (its reply waited for
  QUIT_SAY_S at most: `answer`). The park still wanted is kept in the crash marker with the game's process it was
  first wanted on (`_mark`: `_kept`, marker.wanted; one the loop drops once the game is another process, the guard
  stood down with it, `_drop_relaunched`), and the next start after a clean end wants it again, as it was, on that
  same process and map alone (`_start`: marker.carried; a game started again has her at login or in town, another map
  maybe on another), the guard's by its mode (the reply says so, by the mode that start reads); none halted on the
  Truth Booth (she may be on another map), none after a hard stop (owner question 73: none wanted after it, nor with
  its gate shut at the end, `_end`, nor after one asked as the agent ends, `_unkeep`). A Lie Detector's pass dialog
  not seen gone as the agent ends (`_kept_unseen`: a quit's or a restart's bound, parked or not, or halted on a Lie
  Detector whose cycle isn't over, its own or a hunt's wait's, whatever ends the agent there) is kept in the crash
  marker apart from any park, with the game's process then (`_mark`: `_dialog_kept`, marker.dialog), and the next
  start on that same process, whatever its map and whether a park is kept, holds every park of hers for a look at it
  (`_start`: marker.unseen, `park_unseen`); none after a hard stop either (`_end`, `_unkeep`: owner question 73).
- `run --restart`'s quit (Stop's `restart`, by RUN_RESTART: the owner's answer (a) of 2026-11-24's third round) ends
  the agent at once, with no park of its own and no wait for the game (`_restart_ends`), where the new agent takes
  over the park it would pass it: by what the restart's request tells of that agent (Stop's `next_map` and
  `next_guard`: agent.main's `_next_agent`), its guard on and the map it will watch the one she's on here (the crash
  marker's, `_map_now`, which its start's marker.carried compares). Where it won't (another map, its guard off or on
  alert only, either not told: fail closed; `_wont_take`), the restart is a `ctl stop --quit` from its posting on
  (`_first_park`: the owner's answer 2 of 2026-11-25, "the old agent parks her first by the quit's rule, then ends"),
  said in lab/agent.log as it's taken, its words `run --restart`'s (`_who`, `_said_as`), no hunt started after it,
  its reply's bound a quit's: she parks by the quit's rule above (the game brought to the front at once and her park,
  QUIT_WAIT_S at most; hunting, her hunt's stop's; after a Lie Detector, its option B and the pass dialog's rule),
  parked, its reply says why first (FIRST); not, it says so plainly, that the new agent won't park her and why
  (WONT_PARK), and pages as a quit does; known parked, as a quit; then the agent's end. Else the park it wants (one
  wanted already, or the one a quit would have made; with no game window, none) passes to the new agent through the
  crash marker as a clean end keeps it (`_kept`), its guard's to make once the game is in front and nobody plays her,
  by its own rules (it never brings the game forward: `_wanted`), said in its reply and lab/agent.log
  (`_quit_answer`), nobody paged (the new agent takes her over); hunting, her hunt
  stopped with no park of the agent's own and no wait for the game (its session's stop asks none, its cancel left
  alone, StopAsked's `restart`, `_quit_hunt`), its stop's park passed on. Only these finish first: a park or retreat
  moving her as it came, to its end (then, short, its park passed on); a Lie Detector under way (its alarm up as the
  end comes, read again then: one come after the tick's first read too, `_restart_ends`), waited out as a quit waits
  one out, till its pass dialog is seen gone (RESTART_WAITS_OUT: the agent's own OK click on it kept, which its end
  would lose with its perception service; not known for the game behind or minimized, the agent brings the game to
  the front itself to look once nobody has used the keyboard or mouse for FRONT_QUIET_S, its one bring-forward,
  `_quit_front`'s `look`: a quit's look goes at once, the owner's answer 3 of 2026-11-25, which doesn't reach it; none
  at a client size the dialog isn't looked at, `_kept_size`, a minimized game whose size isn't known yet restored
  once), PASS_DIALOG_S from its clear at most, or QUIT_WAIT_S from its taking where that's later (then the dialog's
  words in its reply, the park passed on with its dialog not seen gone said, and that dialog kept apart from it, the
  new agent holding every park of hers for a look: `_park_unseen`), then the end, the park wanted after it passed
  on. Known parked, it says so and keeps
  none, as a quit; a hard stop keeps its rule (none kept); halted on an error, no halt lifted, the park passed on,
  but with the Lie Detector's alarm up (an error's halt doesn't halt on it) out of it onto the Lie Detector's, waited
  out first (`_quit_halted`); one posted in a quit's wait makes it the restart's (one that parks her first stays a
  quit's). Its reply waited for RESTART_SAY_S at most (`answer`; one taken as a quit, QUIT_SAY_S).
- `tour --loop`'s end (Ctrl+C, Ctrl+Break, its console's close, no reply in time: agent.ctl._held) asks a held stop,
  which names the hunt it asked (Stop's and Hunt's `held`) and ends it alone with nothing of the agent's own sent for
  it, whoever ended the command maybe at the game: running, as `ctl stop` but with no park (StopAsked's `held`: she
  stays where she is, a park wanted, the guard's, which it makes only once nobody plays her, unless it's off or on
  alert only); its session's retreats and parks (her park at its end, a stop's retreat) stopped where she is or never
  begun (the session's cancel, set with that stop: agent.session.Stop.ask), the park left wanted, the guard not stood
  down, and so what the agent does after its session (the park after its failure, her retreat from the Lie Detector
  come at its last park's end: `_ended_held`), the failure said and paged with no park, a park wanted, the guard's
  (`_failed`); its stack still to be built, none built, and being built, its start cut short at its next step, plan
  or look, the hunt not told it hunts (agent.session.Stop.stopping: `run_session`); not started yet, withdrawn,
  nothing wanted; and a hunt it names that reaches the agent after it (its request on a connection of its own) never
  starts (`_held_posted`, HELD_GONE).
- The game sent behind while she hunts (the owner's answer 2 of 2026-11-19): each time is a loss, said with how it
  comes back (her looks', once nobody has used the keyboard or mouse for FRONT_QUIET_S; while her hunt's stop for a
  `ctl stop --quit` waits for it, the agent's own at once, QUIT_BACK: `_front_back`, but only on a loss Windows has
  told since the agent's own last bring-forward came, its word alone counting it, UNTOLD_LEFT: `_front_quiet`,
  FrontWatch.came; nothing once the takeover is counted); at the
  policy's focus_losses within focus_loss_window_s the hunt is taken over (`_front_taken`, on the desktop thread): its
  stop asked, every plan cut (not with the alarm up), and the front held (`front_refused`: nothing of the agent's
  brings the game forward, her pet isn't tended and no Alt+Enter of its own goes) until the next `ctl hunt` the loop
  takes, started or queued in WAITING (`_on_hunt`; one queued that never starts puts the hold back, `_put_back`); IDLE
  meanwhile, its status saying so; `ctl hunt --wait` exits as for a stop by hand (hunt_exit).
- The hard stop (`Stop(now=True)`: `ctl stop --now`, `stop-player`; HardStop: the agent process, a lab/STOP it didn't
  write): the process's gate shut, then every plan cut at once, the alarm up or not (control.client.stop_all: from
  then on every send, submit and splice of the process is refused, whatever asks it, the Lie Detector's kinds too,
  until `ctl resume` or the agent's end), the running activity cancelled (a session over, Over.STOPPED, no park, no
  resume; one whose stack is still to be built isn't, and one whose stack is being built is over, its start cut short
  at its next plan, and runs no segment), no park wanted after it (none for the guard to make: its episode left
  pending ended too, `on_stood_down`; but a Lie Detector cycle it came in once its clear was seen, the agent's own or
  a session's wait's, is kept, and `ctl resume` with its alarm down goes back to it, the park after it wanted at its
  end as it would have been: `_own_cycle`, `_back_to_cycle`), the commands posted before it and not taken yet answered
  as overtaken (a `ctl resume` among them doesn't undo it), and HALTED(STOPPED), where nothing is sent and hunts and
  parks are refused until `ctl resume` (a failure of the loop's own lifts none of it). Asked as the agent ends, it
  still cuts every plan.
What fails in the loop's own machinery halts it (HALTED(ERROR), paged; halted already, its halt kept), as often as it
fails: a `ctl resume` out of it doesn't make the next failure pass.
Each transition is said through `log`, a telemetry event ("agent") and the crash marker (agent.marker,
lab/session.json): its next start wants an urgent park (WantedPark by "crash"), the guard's to make, if it died
hunting, parking or retreating, and after a clean end the park it still wanted then, on the same game and map, and
holds every park of hers for a look at a Lie Detector's pass dialog it ended with not seen gone, on the same game
whatever the map (see `ctl stop --quit` above). A session keeps the PC awake while it runs (the ports' desktop:
window.keep_awake).
Each idle stretch and park of its own records to its own telemetry file when it's given `telemetry`
(telemetry_activity: `pet`, `nav-park`; a segment, `tour`, the session's). How its last session ended is in its
snapshot (`last_hunt`, with the exit code `tour --loop` had for that end: hunt_exit), which `ctl hunt --wait` follows.

What it knows of the world outside the hunt is its ports' (agent.ports: LivePorts; the simulator's sim.fakes.SimPorts),
and her retreat asks them before it sends anything. run_once and run_session say nothing of their own: the lines above
are said through the activity's hunter's log, a session's through the session's; only the loop says its own.
"""

import contextlib
import dataclasses
import os
import random
import threading
import traceback
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol

from .. import gcstats, paths, telemetry, window
from .. import settings as settings_file
from ..behavior import retreat as retreats
from ..behavior.retreat import Cancel, Outcome, Retreat
from ..behavior.safety import HuntStop, SafetyStop, StopAsked
from ..control import alarm, client
from ..control.lie_recorder import END_S, TRUTH_BOOTH
from . import marker
from .control import KEPT_WHEN, NEW_WANTS, PASS_DIALOG_S, QUIT_LIE_S, QUIT_WAIT_S, WONT_PARK
from .session import (FRONT_QUIET_S, SEGMENT, TAKEN_BY, Failed, Frames, FrontWatch, HuntPolicy, HuntSession,
                      HuntStopped, LieDetected, Over, PassDialogUp, SegmentEnd, Stopped, TakenOver, TimeUp)
from .states import Halt, Reply, Snapshot, State, WantedPark  # (Reply: a command's answer, kept with the states)

FLUSH_S = 10.0  # s an activity's end waits for its pages to go before it goes on (control.alarm.page beeps 1.2 s)
TICK_S = 0.25   # s between the agent's ticks, and between looks at the Lie Detector's alarm while a session waits on it
                # (the Watchdog's 4 a second)
RESUME_SETTLE_S = 2.0  # s from its alarm's clear to a session's resume (the grind loop's 2 s), and to the agent's idle
# (owner question 36) A cycle whose test wasn't seen (none of its forms a test's) is resumed no sooner than its
# warning's lead (control.alarm.WARNING_LEAD_S) and this long more from its sighting: a test the spotter doesn't know
# (the 2026-11-05 "Click all bats" quiz) runs its 10 s answer time out unseen, and the watchdog's END_S may clear its
# alarm meanwhile, with the test still on screen.
UNSEEN_TEST_S = 10.0
OCR_WAIT_S = 3.0  # s a session's freeze waits for its OCR's models' load (the hunter's ocr_warm), as __main__._freeze
TIME_UP_BY = "the hunt's time up"  # for whom a session's last park was (Outcome.by)
# The park wanted after a Lie Detector a session didn't resume from (WantedPark's why, and for whom): no park of the
# Supervisor's own, the person has just answered the test at the keyboard; the guard decides, by hand or not, its mode.
AFTER_LIE_DETECTOR = "after the Lie Detector"
LIE_DETECTOR_WANTED = "lie detector"
STOPPED_NOW = "stopped now"  # (a hard stop: Stop.ask(now=True)) its session's end, said: no park, none wanted after it
# Each stop's page's kind of alert (gamelab.settings.Alerts, [alerts]), by its telemetry event; any other stop's is
# "hunt_stop" (out of darts, out of MP, too strong, her HP number not read)
ALERT_OF = {"safety_stop": "safety_stop", "key_check_stop": "key_check", "stat_window_stop": "stat_window"}
LIE_DETECTOR_BY = "the Lie Detector"  # for whom a retreat from the Lie Detector was (Outcome.by); the park wanted
                                      # after it is by LIE_DETECTOR_WANTED, as after its clear (one spelling a cause)
# --- the agent's loop's ---
STOP_SAY_S = 300.0  # s a stop's or a park's reply waits at most for her park to end (`gamelab stop` waited as long
                    # before it was `ctl stop`'s alias; `ctl stop --quit`'s wait, QUIT_WAIT_S, and her
                    # park's 180 s within it)
REPLY_S = 60.0      # s any other command's reply is waited for at most (a hunt's start builds her stack: about 6 s)
# s a `ctl stop --quit`'s reply waits at most (agent.main asks the agent's end once it's in): its wait for the quiet
# and the game and her park (STOP_SAY_S), a Lie Detector come meanwhile waited out (control.QUIT_LIE_S from its sighting
# at most, then RESUME_SETTLE_S, and its pass dialog seen gone, control.PASS_DIALOG_S from its clear at most), its wait
# again (QUIT_WAIT_S) and her park's 180 s (behavior.retreat.PARK_S), with REPLY_S's margin: 1262 s
QUIT_SAY_S = STOP_SAY_S + QUIT_LIE_S + RESUME_SETTLE_S + PASS_DIALOG_S + QUIT_WAIT_S + retreats.PARK_S + REPLY_S
# ... and `run --restart`'s (Stop's `restart`: the owner's answer (a) of 2026-11-24's third round), which waits for no
# game and makes no park: a park or retreat moving her as it came, to its end (PARK_S at most), and a Lie Detector come
# then or under way, waited out (QUIT_LIE_S from its sighting at most, then RESUME_SETTLE_S, and its pass dialog seen
# gone, PASS_DIALOG_S from its clear at most), with REPLY_S's margin: 932 s, seconds where neither is (one whose new
# agent won't take her park over is a quit's, QUIT_SAY_S: `_first_park`)
RESTART_SAY_S = retreats.PARK_S + QUIT_LIE_S + RESUME_SETTLE_S + PASS_DIALOG_S + REPLY_S
BUILD_AGAIN_S = 30.0  # s between tries at building her idle hunter after one failed (the client at a size her eyes
                      # aren't calibrated for, the perception service not up yet; not the game minimized: GameAway),
                      # or at once once a care feature has set right what failed it (`build_soon`)
LOCK_LOOK_S = 5.0   # s between looks at whether the desktop is locked while a hunt's looks have nothing to act on
LOCKED = "the desktop is locked"  # why it waits, in words (and why her hunt stands still) ...
LOCK_UNKNOWN = "whether the desktop is locked isn't known"  # ... and with the lock not known (fail closed)
CTL_STOP, CTL_PARK, CTL_HUNT = "ctl stop", "ctl park", "ctl hunt"  # who asked (a command's `by`, the marker's)
CTL_STOP_NOW = "ctl stop --now"  # who asked a hard stop that names nobody else
# (`ctl stop --quit`, Stop's `quit`: the owner's answers 2 of 2026-11-22, (b) of 2026-11-24's third round and 3 of
# 2026-11-25) the agent's end it asks, once answered (`stopping`'s why); how she parks for it, in words: with the game
# behind or minimized, the agent brings it to the front itself at once, a minimized one restored, through its gate
# (`front_refused`: Windows telling the foreground's changes, a key player up, no quiet rule), and parks her at once
# (QUIT_FRONTS), while nobody has used the keyboard or mouse since; with the game in front already, not by the agent's
# own bring-forward, or touched since it, once nobody has used the keyboard or mouse for FRONT_QUIET_S (QUIT_QUIET: the
# desktop's input age, anyone's, the agent's own aside); both in a phrase, QUIT_PARKS; after a Lie Detector the quit
# waited out, its option B, the quiet rule whoever brought the game forward (QUIT_PARKS_AFTER); taken while she hunts,
# her hunt's stop parks her at its next look with the game in front, whoever is at it (QUIT_HUNT_PARKS: `_quit_hunt`);
# QUIT_WAIT_S at most from its taking: `_quit_tick`); what a hunt asked while it waits or parks her for it is told, and
# a stop or a park past its own wait (a park waits with it, and a stop while nothing of its runs yet), by the rule her
# park goes by then (QUITTING, QUITTING_AFTER, QUITTING_HUNT: `_quitting_words`; the review of S1J-quit-now found
# QUIT_PARKS said in its wait again after a Lie Detector, and while she hunted); what its gate says to a plan's focus
# meanwhile (the agent brings the game forward itself, not by a plan: QUIT_HOLDS); its why at the end of its wait with
# the keyboard or mouse in use all through it, the quiet rule holding her park (KEPT_IN_USE); the page of a quit that
# leaves her not parked ([alerts] guard); and its reply with no game running (no game window: none paged, the review of
# S1X-quit, her character in no game)
CTL_STOP_QUIT = "ctl stop --quit"
QUIT_FRONTS = "the agent brings the game to the front itself at once and parks her"
QUIT_QUIET = f"she parks once nobody has used the keyboard or mouse for {FRONT_QUIET_S:g} s"
QUIT_PARKS = (f"she parks, the game brought to the front by the agent at once where it's behind, or, in front "
              f"already or touched since, once nobody has used the keyboard or mouse for {FRONT_QUIET_S:g} s")
QUIT_PARKS_AFTER = (f"{QUIT_QUIET} (the agent's own Lie Detector clicks aside), the game brought to the front by the "
                    "agent at once where it's behind")
QUIT_HUNT_PARKS = ("her hunt's stop parks her at its next look with the game in front, the game brought to the front "
                   "by the agent at once where it's behind")
QUITTING = f"the agent is stopping: `ctl stop --quit` parks her first ({QUIT_PARKS}), then it ends"
QUITTING_AFTER = f"the agent is stopping: `ctl stop --quit` parks her first ({QUIT_PARKS_AFTER}), then it ends"
QUITTING_HUNT = f"the agent is stopping: `ctl stop --quit` parks her first ({QUIT_HUNT_PARKS}), then it ends"
QUIT_HOLDS = "`ctl stop --quit` waits: the agent brings the game to the front itself, not a plan's focus"
KEPT_IN_USE = (f"the keyboard or mouse was in use all through its {QUIT_WAIT_S:g} s (she parks only "
               f"{FRONT_QUIET_S:g} s after its last use)")
IN_USE = f"the keyboard or mouse was used within {FRONT_QUIET_S:g} s"  # (the gate's words start so: `_front_quiet`)
FRONTED = "the game brought to the front by the agent"  # (its first tick did: the park wanted meanwhile's why)
# ... and its why at the end of its wait where the agent brought the game forward and it was sent behind again before
# she could park, each time (her hunt's stop's looks, a game minimized again: `_quit_not_front`)
SENT_BEHIND = f"the game was sent behind again each time the agent brought it to the front in its {QUIT_WAIT_S:g} s"
# ... and how the game sent behind while her hunt's stop waits for it comes back, in the loss's words (FrontWatch's
# `back`: `_front_back`): at once, by the agent's own bring-forward at her next look (`_quit_hunt`), not by her looks'
# quiet rule (the review of 11bc6e1f found agent.log saying "brought back once nobody has used the keyboard or mouse
# for 10 s" there)
QUIT_BACK = f"brought back to the front by the agent at once for `{CTL_STOP_QUIT}`, and she parks then"
# ... but only once Windows has told the game left the front since the agent's own last bring-forward came, its word
# counting that loss (the takeover's among them), where her look reads it behind first: what its gate says till then
# (`_front_quiet`, FrontWatch.came)
UNTOLD_LEFT = ("Windows hasn't told yet that the game left the front, a loss of her hunt's: it's brought back once "
               "it has")
# ... and why a bring-forward of the agent's that came isn't taken for its own (`_quit_front`: her park by the quiet
# rule, QUIT_QUIET, and the window fix's hold after the game's return kept, `own_return`): where the game was as it
# began not known (a read of `minimized` or `in_front` not told: it may have been in front already, someone at it), or
# someone's keyboard or mouse input in it (their click may have brought it, Windows' foreground lock holding the
# agent's back), or that not told (the review of 11bc6e1f found both taken for the agent's own, her park at once over
# someone typing at the game)
FRONT_NOT_KNOWN = "where the game was as it began isn't known"
INPUT_IN_IT = "someone's keyboard or mouse input came as it did"
INPUT_UNTOLD_IN_IT = "whether the keyboard or mouse was used as it did can't be told"
# (`_quit_front`, a quit's own wait: not her hunt's stop's, whose park waits on no look) why the agent doesn't bring the
# game to the front itself for her park, in words: at a client size the pass dialog isn't looked at and nothing of the
# agent's own sets right (`_kept_size`, `size` its words: full screen or windowed at another size with the window fix
# off or given up; the wrong resolution has a quit answered at once, `_wrong_resolution`) no look follows its own
# bring-forward, which her park
# after it waits for (`_dialog_after_front`), so none is made, as the agent's own look after an idle Lie Detector makes
# none there; set back and brought to the front by the person, she parks by the quiet rule (the game minimized there:
# QUIT_SIZE); waiting on what the game in front doesn't mend (`_waiting_not_on_the_game`: her idle hunter's build
# failing at that very size among it), she parks once that's over too (QUIT_SIZE_WAITS, `waiting` its words: the
# review of 8b5753a1 found QUIT_SIZE's "brought there, she parks" said where her idle hunter can't be built); and, so,
# its why at its wait's end, the game behind (QUIT_SIZE_END: not set back and brought there; the review of 8b5753a1
# found "the game wasn't brought to the front" said of a game the person had brought there and played) (the audit of
# S1J found the game pulled over the person's window again and again at a size the dialog isn't looked at, her park
# never coming, and the reply blaming the keyboard and mouse)
QUIT_SIZE = f"the agent doesn't bring the game to the front itself ({{size}}): set back and brought there, {QUIT_QUIET}"
QUIT_SIZE_WAITS = (f"the agent doesn't bring the game to the front itself ({{size}}): brought there, she parks once "
                   f"that's over and nobody has used the keyboard or mouse for {FRONT_QUIET_S:g} s ({{waiting}})")
QUIT_SIZE_END = (f"the game wasn't set back and brought to the front in its {QUIT_WAIT_S:g} s, and the agent doesn't "
                 "bring it there itself ({size})")
# ... but where the agent has brought the game to the front itself already (a minimized game whose size it didn't know,
# restored once: its size read then, none brought forward after it), her park after that waits for a look since that
# has the pass dialog not up (`_dialog_after_front`), which can't come there whoever brings the game forward: why she
# can't park in that wait, in words with no Lie Detector come since the agent's start among it (`_park_held`, for good:
# `_for_good`; the review of 994b93f8 found QUIT_SIZE's "brought there, she parks" said there, its end's "the game
# wasn't brought to the front" of a game the agent had restored, and the Lie Detector's dialog's words where none came)
FRONT_UNSEEN_HEAD = ("the agent brought the game to the front itself, and her park after that waits for a look that "
                     "has no Lie Detector's pass dialog up")
FRONT_UNSEEN = f"{FRONT_UNSEEN_HEAD}, which doesn't come at its client's size ({{size}})"
# ... and what a command it refuses, or a stop or a park waiting with it, is told of its wait there (`_quitting_words`:
# QUITTING's rule said where nothing is brought forward, the review of 994b93f8), `rule` its rule there (`_size_rule`)
QUITTING_SIZE = "the agent is stopping: `ctl stop --quit` waits to park her first ({rule}), then it ends"
# (its wait over, WAITING on her idle build that failed at a client size the window fix has just set right: built at
# the next tick, `build_soon`) why she isn't parked: the review of S1Z-quit-now found the failed build's words said of
# a client already right
SET_LATE = (f"the game's client was set right too late in its {QUIT_WAIT_S:g} s for her park (her idle hunter not "
            "built again yet)")
# ... (the desktop's input age not told: someone counts as at it) why her park with the game in front waits, and its
# why at the end of its wait with the game in front all along that, nothing to bring forward (the review of dae952ff
# found it said as "the game couldn't be brought to the front")
UNTOLD = "whether the keyboard or mouse is in use can't be told"
UNTOLD_IN_FRONT = (f"whether the keyboard or mouse was in use couldn't be told in its {QUIT_WAIT_S:g} s, the game in "
                   f"front (she parks only once nobody has used either for {FRONT_QUIET_S:g} s)")
QUIT_TITLE = "MapleStory: she isn't parked"
# (`run --restart`'s quit, Stop's `restart`: the owner's answer (a) of 2026-11-24's third round) who asks it (its
# `by`, the agent's end's why); what a hunt or a `ctl resume` asked meanwhile is told; its reply's head where it made
# no park (none of its own: the park it wants passes to the new agent through lab/session.json, which its guard makes
# by its own rules); what its gate says (nothing of the old agent's brings the game forward); and its wait out of a
# Lie Detector under way, in HALTED's why (RESTART_WAITS_OUT)
RUN_RESTART = "run --restart"
RESTARTING = ("the agent is stopping: `run --restart` ends it once what moves her or a Lie Detector under way is over, "
              "with no park of its own")
RESTARTS = "`run --restart` ends the agent at once, with no park of its own"
RESTART_HOLDS = "`run --restart`: nothing of the old agent's brings the game forward"
# (the owner's answer 2 of 2026-11-25: "when the new agent won't take the park (another map, or its guard off or on
# alert only), the old agent parks her first by the quit's rule, then ends") `run --restart`'s quit whose new agent
# won't take over the park this agent would pass it, by what the restart's request tells of that agent (Stop's
# `next_map` and `next_guard`), is taken as a `ctl stop --quit` (`_first_park`): why that agent won't (its guard off or
# on alert only, NEXT_OFF, NEXT_ALERT; another map than the one she's on here; either not told, NEXT_UNTOLD: fail
# closed), said in lab/agent.log as it's taken, and after how she came out in its reply and its log line: not parked,
# that the new agent won't park her (WONT_PARK: agent.control's), paged as a quit's; parked, why she was parked first
# (FIRST)
NEXT_OFF = "its guard will be off"
NEXT_ALERT = "its guard will be on alert only"
NEXT_UNTOLD = "the map it will watch or its guard's mode isn't told"
FIRST = "parked before the agent ends, as the new agent won't take her park over"
# ... and so, in the words of a `run --restart`'s whose own new agent would take her park over, taken as a quit for
# another's that won't (`_first_park`, `_own_words`: the review of S1J-restart-park found both told the same)
WONT_PARK_OTHER = f"another `{RUN_RESTART}`'s new agent won't park her"
FIRST_OTHER = f"parked before the agent ends, as another `{RUN_RESTART}`'s new agent won't take her park over"
# (the owner's answer 1 of 2026-11-24's second round) A `ctl stop --quit` taken idle or waiting while the guard knows
# she's parked (`_known_parked`): its reply, at once, before where her last park left her (as her last outcome has the
# place), no park of its own made; and why none was, in lab/agent.log
KNOWN_PARKED = "parked: where her last park left her"
NOBODY_SINCE = "nobody playing her since"
# (a `ctl stop` or `ctl park` waiting with a `ctl stop --quit`) what it's told before the quit's end, after what the
# quit waits for (QUITTING; out a Lie Detector, QUIT_WAITS_OUT: `_with_quit`), not "no answer ...: it stands": at once
# while the quit waits out a Lie Detector (one waiting with it as that starts among them), and past its own wait
# (STOP_SAY_S + REPLY_S) whatever the quit waits for, the quit's own reply coming minutes on maybe, past that console's
# wait (agent.control.STOP_REPLY_S: the minor of run H's hand-off)
WITH_QUIT = "waits with it, and the quit's own reply says how she came out"
# (the owner's answer 1 of 2026-11-24) A `ctl stop --quit` with the Lie Detector come waits it out, the agent and its
# key player up all through it, till its pass dialog is seen gone (the owner's answer 2 of its second round: the Lie
# Detector over for her moves only then, `_cleared`): what HALTED's why adds meanwhile (`ctl status`, lab/agent.log:
# `_lie_why`), what's asked of whoever is at the PC (answer the test, close the dialog or leave it for the agent's own
# click, then hands off), her park after it only where one is wanted then (none where her retreat or park in that cycle
# got her there, nor after a hunt left unanswered or taken over: `_quit_lie_over`; the review of ce2e65da found the
# words promising one always), from the dialog's close by the quiet rule whoever brought the game forward (the owner's
# option B of that answer: the agent's own Lie Detector clicks aside, `_Quiet`), the agent bringing the game to the
# front itself at once to see the dialog closed where it's behind (the owner's answer 3 of 2026-11-25), but at a client
# size the dialog isn't looked at, where no look can follow (`_kept_size`: the audit of S1J; NOT_AT_SIZE names those
# sizes alone, the wrong resolution, and another size with the window fix off or given up: with it on, the game is
# brought forward and the fix sets it right before the look, which the review of f4c8b0b8 found these words denying);
# `run --restart`'s, the park wanted after it passed to the new agent, none made, its look by the quiet rule ...
NOT_AT_SIZE = ("but not at the wrong resolution, windowed at 1920x1080 or at another size Alt+Enter twice comes back "
               "to, nor at another size with the window fix off or given up: set it to 1366x768 then")
QUIT_WAITS_OUT = ("`ctl stop --quit` waits it out: answer the test at the game, close its pass dialog or leave it for "
                  "the agent's click (with the game behind, the agent brings it to the front itself at once to see "
                  f"the dialog closed, {NOT_AT_SIZE}), then keep your hands off the keyboard and mouse for "
                  f"{FRONT_QUIET_S:g} s: where a park is wanted after it, she parks then, within {QUIT_WAIT_S:g} s of "
                  "the dialog's close, then the agent ends")
RESTART_WAITS_OUT = ("`run --restart` waits it out till its pass dialog is closed (answer the test at the game, then "
                     "close the dialog or leave it for the agent's click; with the game behind, the agent brings it "
                     f"to the front itself to see that once nobody has used the keyboard or mouse for "
                     f"{FRONT_QUIET_S:g} s, {NOT_AT_SIZE}): then the agent ends, the park wanted after it, if one is, "
                     "passed to the new agent")
# ... why its halt won't clear by itself, so the quit ends with her not parked: no key player up to clear an answered
# one's alarm (one started again refuses to start with it up, and the Keeper holds it: an alarm left up by the agent
# before, a hard stop's), and its alarm still up past the longest cycle the game makes (QUIT_LIE_S from its
# sighting) ...
NO_CLEARER = "the Lie Detector's alarm is up with no key player up to clear it: nothing moves her"
RAN_ON = (f"the Lie Detector's alarm is still up {QUIT_LIE_S:g} s after it came, past the longest cycle the game "
          "makes: nothing moves her with it up")
# ... and what a quit's reply and page say when the agent ends with the alarm still up (`_alarm_stays`: a hard stop,
# the Truth Booth, the agent's end by Ctrl+C or the like; agent.main's `ctl stop --now --quit` and its shutdown's line
# too): nothing clears it then but `clear-alarm` (the key player stopped with the agent, and held at the next start
# while it's up), which refuses till the Lie Detector has been off the screen lie_recorder.END_S; and what a start
# halted on it doesn't watch meanwhile (UNWATCHED): no guard pass halted, no idle hunter built to feed her Vitals (her
# potions, her death), and her key player held, so another Lie Detector raises no alarm and pages nobody (the audit of
# S1Y-ld-quit found "until the agent starts again" said of a start that watches nothing, and `ctl status`'s "the
# guard: on" with it) ...
UNWATCHED = "no guard, no page for her potions, her death or another Lie Detector"
ALARM_STAYS = ("the Lie Detector's alarm stays up: the agent's next start halts on it, nothing sent and nothing "
               f"watched ({UNWATCHED}), until `python -m gamelab clear-alarm` (once the Lie Detector has been off the "
               f"screen {END_S:g} s)")
STAYS_PARK = "and the park it wants is made only after that"  # (... with a park kept for that start)
# (the agent's start with the alarm up: `_start`) HALTED's why, and `ctl resume`'s words, while it's up (halted on it
# again in that run too, after a hard stop's `ctl resume`, say: `_lie_why`): the agent before ended with it up, and
# nothing clears it but `clear-alarm` (its key player held while it's up)
ALARM_LEFT = ("the Lie Detector's alarm was up as the agent started: nothing clears it but `python -m gamelab "
              f"clear-alarm` (once the Lie Detector has been off the screen {END_S:g} s), and nothing moves or watches "
              f"her till then ({UNWATCHED})")
NO_WINDOW = "no game window"  # (WAITING) why, in words: the game isn't running
NOTHING_TO_PARK = f"no game is running ({NO_WINDOW}): nothing to park"
# (a park wanted dropped once the game is another process: `_drop_relaunched`) for whom the guard is stood down then
RELAUNCHED = "the game started again"
FAILURE_BY = "the hunt's failure"  # for whom the park after a hunt that failed is (Outcome.by)
IDLE_RECORD, PARK_RECORD = "pet", "nav-park"  # the telemetry names of an idle stretch and of a park of the agent's own
RETREAT_NAME = "retreat"  # the activity name of a retreat from the Lie Detector with no hunt running
ALARM_UP = "the Lie Detector alarm is up: nothing moves her"  # (HALTED(LIE_DETECTOR)) why, in words; and once its
# alarm has cleared, while the agent waits before it goes on (RESUME_SETTLE_S, a test never seen in its cycle:
# `_cleared`)
ALARM_CLEARED = "the Lie Detector's alarm has cleared: nothing moves her until the agent goes on, shortly"
# ... and as a `ctl stop --quit` taken then is told (the agent ends before it goes on: the review of 2a30a90b found
# ALARM_CLEARED's "goes on, shortly" said of an agent that was ending)
ALARM_CLEARED_ENDING = "the Lie Detector's alarm has cleared, but the agent ends before it goes on: nothing moves her"
# (the owner's answer 2 of 2026-11-24's second round: "you can not move her if the 'successfully passed' dialog is still
# up") The Lie Detector's pass dialog ("You have successfully passed the Lie Detector Test"), as the perception
# service's looks have it (the ports' `dialog`: localization.service's, every DIALOG_LOOK_S): no move of hers starts
# while it's seen up, nor once seen up till it's seen gone (`pass_dialog_up`: WAITING on it, `_why_waiting`,
# DIALOG_LEFT, a hunt's start and its looks, the guard's park, her pet's food, and retreat_to_safety's own check), nor,
# once the agent has brought the game to the front itself, before a look since has it not up (`_dialog_after_front`),
# and after a Lie Detector none starts until it's seen gone (`_dialog_holds`): not seen on every look for DIALOG_GONE_S
# (looks in a row, then a short settle; none older than the agent's own last bring-forward), not known counting as up
# (fail closed: DIALOG_UNKNOWN; for the game behind or minimized, a quit's, a restart's and a hunt's resume's wait has
# the agent bring the game to the front itself to look, by their own rule on input, and with none of those waiting on
# it the agent's own wait, by the quiet rule, IDLE_LOOKS tries a clear at most: `_idle_front`), no game window as gone
# (a closed game has none). HALTED on the Lie Detector meanwhile, its why saying so (DIALOG_UP while the Violetta
# watcher may still click its OK, control.violetta_live: within PASS_DIALOG_S of the clear; DIALOG_LEFT past it, paged
# once: DIALOG_TITLE, DIALOG_PAGE), as a `ctl park` or `ctl hunt` asked then is told
DIALOG_GONE_S = 2.0
# (an unmoved quit, her retreat from the Lie Detector there: `_quit_lie_over`, `_unmoved_since`) the input that may
# have moved her since, in words: since its pass dialog was last seen up in its cycle, its close among it (a key right
# after the close can't be told from the close itself: Windows tells one last input, sampled every QUIET_LOOK_S then,
# and the dialog is looked at every localization.service.DIALOG_LOOK_S; the review of 27904200 found one 0.2 s after
# the close uncounted, "parked" said from her retreat alone), or, it not seen up, since its test's end ...
UNMOVED_INPUT = ("someone's keyboard or mouse input since the Lie Detector's pass dialog was last seen up, or since its "
                 "test's end where it wasn't seen")
# ... and, that dialog not seen gone by the quit's or the restart's bound (`held`), the park wanted after it (or one
# wanted already) is kept for the next start, or passed to the new agent, with that said, and the dialog kept apart
# from it, parked or not (`_park_unseen`: the crash marker's `dialog`, marker.UNSEEN), so that agent holds every park of
# hers till a look has the dialog not up (`park_unseen`, KEPT_UNSEEN: the dialog may still be up, and a look not known
# holds nothing of a park else; the audit of S1J found that park made blind to it where her retreat fell short, and none
# kept where it got her there, UNMOVED_UNKEPT; the audit of run J, the dialog lost with no park kept): what the reply
# adds to its next start's park (agent.control's KEPT_WHEN), and why a park of hers waits meanwhile, the guard's "She
# can't park yet", a quit's, a `ctl park`'s or a `ctl stop`'s words (KEPT_UNSEEN), with the client's size where no look
# can come (`_kept_size`); whatever park is wanted since, by whomever (the review of 994b93f8 found a quit's, a `ctl
# park`'s and a `ctl stop`'s parks made into it, and the hold dropped with the park it was kept on, the guard's parks
# made after it)
KEPT_UNSEEN = ("the Lie Detector's pass dialog wasn't seen gone as the agent before ended, and no look has had it not "
               "up since (a look made with the game in front at its own 1366x768 alone)")
# ... and what the next start says in lab/agent.log as it reads that dialog kept (`_start`: marker.unseen), whatever its
# map and whether a park is kept
UNSEEN_START = ("the Lie Detector's pass dialog wasn't seen gone as the agent before ended: every park of hers waits "
                "till a look has it not up (a look made with the game in front at its own 1366x768 alone)")
# ... and so in this agent's run after a hunt taken over in its wait to resume after a Lie Detector with that dialog not
# seen gone (`_taken_waiting`, `_unseen_words`: the session over with no cycle handed to the agent, so not halted on
# it; the review of ac3c5f24 found a park kept after it with nothing said of the dialog, the next start's parks held
# only by a look that had seen it up), the dialog kept for the next start with it (marker.UNSEEN: KEPT_UNSEEN there)
TAKEN_UNSEEN = ("the Lie Detector's pass dialog wasn't seen gone as the hunt was taken over in its wait to resume, and "
                "no look has had it not up since (a look made with the game in front at its own 1366x768 alone)")
# ... and how a park asked meanwhile is wanted (`_on_park`, `_on_stop`: a park wanted, the guard's then)
KEPT_ONCE = "once a look has had that dialog not up"
DIALOG_UP = ("the Lie Detector's pass dialog is still up: nothing moves her until it's closed (the agent clicks its OK "
             "about a minute after it showed, or close it at the game)")
DIALOG_LEFT = "the Lie Detector's pass dialog is up: nothing moves her until it's closed at the game"
# (the review of S1Z-ld-dialog: the commonest cause is the game behind or minimized, whose frames are unfit to look at)
NOT_SEEN_IN_FRONT = "the game not seen in front at its own 1366x768: behind, minimized or another size"
# (the audit of ded92acf: at another size the look never comes by itself, so the words say what lets it come: the game
# in front at 1366x768, which the window fix sets itself where its gate lets it, `dialog_unseen`)
DIALOG_UNKNOWN = (f"whether the Lie Detector's pass dialog is still up isn't known ({NOT_SEEN_IN_FRONT}): nothing "
                  "moves her until it's seen gone, with the game in front at 1366x768")
DIALOG_TITLE = "MapleStory: the pass's dialog is still up"
DIALOG_PAGE = "the pass's dialog is still up: close it at the game; nothing moves her till then"
DIALOG_PAGE_UNKNOWN = (f"whether the pass's dialog is still up isn't known ({NOT_SEEN_IN_FRONT}): close it at the game "
                       "if it is, and leave the game in front with its client at 1366x768; nothing moves her till "
                       "it's seen gone")
# (her pet's tend: `dialog_unsure`) why its keys wait on a pass dialog that may be up, not known: no look has had it
# not up since the agent's start, the Lie Detector's last alarm, or a key player last down or held by a hard stop (a
# Lie Detector raises no alarm then: the review of cf1c4bfc; the review of S1Z-ld-dialog), a look made with the game
# in front at its own 1366x768 alone
DIALOG_UNSURE = ("whether a Lie Detector's pass dialog is up isn't known, no look having had it not up since the agent "
                 "started, a Lie Detector's alarm was last up or the key player was last down or held (one raises no "
                 "alarm then), the look made with the game in front at its own 1366x768 alone: her pet's keys would "
                 "go into it")
# (agent.care.WindowFeature's words, its episode's first line: `dialog_unseen`) why a client of the wrong size holds up
# the agent then, the window fix setting it right by its own gate
DIALOG_SIZE = "the Lie Detector's pass dialog isn't looked for at this size (at 1366x768 alone)"
# (`_quit_fix`) the wait its window fix's tick runs in, as a failure of that tick says it: the agent's own after a Lie
# Detector (`_cleared`, a quit or a restart waiting on it or not), and a hunt's resume's (`_halted`)
DIALOG_WAIT = "the Lie Detector's pass dialog's wait"
RESUME_DIALOG_WAIT = "the hunt's resume's wait on the Lie Detector's pass dialog"
# (a quit's, a restart's or a hunt's resume's wait after a Lie Detector, or the agent's own with none of those waiting
# on it, its pass dialog not known for the game behind or minimized) what the agent's own bring-forward to look at it
# is, said in lab/agent.log or the session's log
LOOK_FRONT = "the game brought to the front by the agent to look at the Lie Detector's pass dialog (not a move of hers)"
# (the owner's answer 1 of 2026-11-25 to run I's hand-off: "once nobody has used the keyboard or mouse for 10 s, the
# agent brings the game to the front itself to look, as the quit does. Then it carries on, and its own OK click lands if
# the dialog is still up") A Lie Detector's clear with nothing else waiting on it (no quit, restart or hunt's resume),
# its pass dialog not known for the game behind or minimized: the agent's own look (`_idle_front`), by the quiet rule,
# bounded so it never keeps pulling the game over someone's work: IDLE_LOOKS tries a clear at most, each counted
# whether Windows brought the game there or not, each FRONT_QUIET_S after the one before at the soonest (IDLE_AGAIN),
# and only with the game behind or minimized (sent there again, after one that came); what HALTED's why adds meanwhile
# (`ctl status`: `_lie_why`) and its dialog's page at PASS_DIALOG_S then (DIALOG_PAGE_IDLE), where that look can come;
# where its gate refuses it for as long as the reason lasts, none of it coming by itself in that halt (`_idle_never`: a
# takeover's front held, Windows telling nothing of the foreground's changes, no bring-forward, the keyboard's and
# mouse's use not told, the desktop locked till someone unlocks it; or the client at a size the dialog isn't looked at
# and nothing of the agent's own sets right, `_kept_size`'s words), what
# they say instead, why with it (IDLE_NEVER: `idle_yours`, `dialog_page_yours`: the review of 370c3621 found them
# promising a look that never came, the agent halted for as long as the game stayed behind); its tries all made, none
# more that clear, what HALTED's why adds from the last on (IDLE_SPENT: `_idle_tried`, whatever the game's view since,
# in front at another size too: the review of 370c3621 found "it's behind or minimized now" said with it brought to the
# front at another size, and the review of a4df5fc1 the look still promised with none left, the game in front), and
# what the dialog's page at PASS_DIALOG_S says then (DIALOG_PAGE_TRIED, the clear's: none after it); the game behind or
# minimized again after them, said in lab/agent.log and paged once as they run out where that page hasn't said so
# (IDLE_RAN_OUT; DIALOG_PAGE_SPENT, the clear's dialog page), the wait the person's
IDLE_LOOKS = 3
IDLE_LOOK = (f"with the game behind or minimized, the agent brings it to the front itself to look once nobody has used "
             f"the keyboard or mouse for {FRONT_QUIET_S:g} s, {IDLE_LOOKS} tries at most")
IDLE_AGAIN = f"its last try was under {FRONT_QUIET_S:g} s ago: none till {FRONT_QUIET_S:g} s after it"
IDLE_RAN_OUT = (f"the agent has brought the game to the front to look, or tried to, {IDLE_LOOKS} times, and it's "
                "behind or minimized now: it tries no more, so bring it to the front yourself")
IDLE_TRIED = (f"the agent has brought the game to the front to look, or tried to, {IDLE_LOOKS} times, and tries no more "
              "for this Lie Detector")
IDLE_SPENT = f"{IDLE_TRIED}: with the game behind or minimized, bring it to the front yourself"
IDLE_NEVER = "the agent doesn't bring the game to the front itself to look"
DIALOG_PAGE_IDLE = f"{DIALOG_PAGE_UNKNOWN} ({IDLE_LOOK})"
DIALOG_PAGE_SPENT = (f"whether the pass's dialog is still up isn't known ({NOT_SEEN_IN_FRONT}): {IDLE_RAN_OUT}, its "
                     "client at 1366x768, and close the dialog at the game if it's up; nothing moves her till it's "
                     "seen gone")
DIALOG_PAGE_TRIED = (f"whether the pass's dialog is still up isn't known ({NOT_SEEN_IN_FRONT}): {IDLE_TRIED}: bring it "
                     "to the front yourself if it's behind or minimized, close the dialog at the game if it's up, and "
                     "leave the game in front with its client at 1366x768; nothing moves her till it's seen gone")
# (a `ctl stop --quit`'s wait: `_Quiet`) The inputs of one of the agent's own Lie Detector clicks as the key player
# plays it (control.client._lie_click_events: its pointer's trail of moves from the plan's start, the button down at
# LIE_CLICK_DOWN_AT ms and up LIE_CLICK_HOLD ms later, its line written as the plan ends): from its release, the last
# of them, back this far (Windows' steps aside) ...
CLICK_S = (client.LIE_CLICK_DOWN_AT + client.LIE_CLICK_HOLD) / 1000.0
# ... its release no further than this before its line's write (the plan's answer written first, then its line) ...
CLICK_WRITE_S = 1.0
# ... and an input not told yet whose waits this long at most for its click's line (the trail's first move CLICK_S
# before the line, read at the next tick), someone's in the meantime and after; its press LIE_CLICK_HOLD ms before its
# release ...
CLICK_LINE_S = 3.0
HOLD_S = client.LIE_CLICK_HOLD / 1000.0
# ... seen within this of HOLD_S before its release (`_Quiet._fits`): one of GetTickCount's steps (15.625 ms), in which
# Windows tells its last input, as `_Quiet.observe` takes an input read within it past the newest seen for that one
# (two reads of one input at two looks differ by less). Its press and its release are seen at two looks, each read off
# by up to a step, so a click of the agent's own whose two reads put them further off (about 1-5% of the clicks a look
# sees pressed, by a simulation of those steps at the agent's ticks) is taken for someone's input (fail closed); a
# touch within this of where the press falls, seen after a look that had the pointer still (taken for the press), or
# within this past the release (read as that one), or one HOLD_S after the true release within this, a look between
# them having seen that release, the click's line written after that look and no sooner than OWN_KEYS_SLACK_S before
# the touch (the touch taken for the release, the true release for the press), is taken for the click (the review of
# 27904200 found them with OWN_KEYS_SLACK_S, 50 ms, for both: a touch 30-130 ms after the release among them, her park
# after a Lie Detector about DIALOG_GONE_S after it) ...
STEP_S = 0.016
# ... and its trail's moves seldom further apart than this while the pointer moves (the mouse polled at 125 Hz, an
# event wherever the pixel changes: maplehelper.mouse_trail's gaps' 99.9th percentile 0.096 s; 8 of 6,000 trails it
# made have a gap past this, which looks every QUIET_LOOK_S see, about one click in 300 then taken for someone's input,
# the review of 45c46985: fail closed; at looks every TICK_S, one trail in 6,000 had one seen), so Windows' last input
# seen this old at a look has the trail over, or not begun: a new input seen after such a look is the click's first,
# its press or its release, or not its own. A touch between the trail's end and the press is told from the click only
# where a look between them saw the pointer still, and one after the release only where a look between them saw that
# release (Windows tells one last input): looked at every QUIET_LOOK_S while one of the agent's own clicks may be
# played, one within this and a look's interval of the trail's end, or within a look's interval after the release
# (by OWN_KEYS_SLACK_S past its line's write), is taken for the click (the review of cf1c4bfc; the audit of run J found
# the looks every TICK_S alone leaving one within a quarter of a second of either taken for it: caught about 5% of the
# time 0.1 s after the trail's end, 73% at 0.3 s; the review of 126edf74 had found every touch in the click's span
# taken for it, her park after a Lie Detector 2-3 s after it), as are those STEP_S says
TRAIL_GAP_S = 0.09
# ... looked at this often while one may be played (`_nap`: between the agent's ticks, and between a hunt's wait's
# looks at the alarm, halted on a Lie Detector, its alarm up or its pass dialog's wait under way, the Violetta
# watcher's OK click in it, with a `ctl stop --quit`'s or `run --restart`'s watch on): one of GetTickCount's steps
# (15.625 ms), in which Windows tells its last input; every TICK_S else
QUIET_LOOK_S = 1 / 64
BY_HAND = "stopped by hand: `ctl resume` first"  # (HALTED(STOPPED)) what a hunt or a park asked for is told
# (the agent's gate, `front_refused`) Why nothing is brought forward with lab/STOP there: the key player stops (a Lie
# Detector come meanwhile may raise no alarm), and a stop by hand (`stop-player`'s or `ctl stop --now`'s with the agent
# not answering, agent.ctl.stop_here; the file touched) is told to the controller only as the player ends
# (agent.children.Keeper: its hard stop then), which may take tens of seconds after a Lie Detector (its recording's
# write); the agent's own touches (its hard stop's hold, its end's, an orphan player's at its start, a player's restart)
# come with that hard stop held, its end asked or the key player stopping all the same
STOP_THERE = "lab/STOP is there: the key player stops"
# (IDLE or WAITING, the Lie Detector come: `by_hand` answering None) why no retreat of its own is made, in words
NOT_KNOWN = ("whether someone's playing her isn't known (her input not looked at all along lately, or hidden among the "
             "agent's own plans lately, or not told)")
WITHDRAWN = "the hunt asked for while the game was away withdrawn"  # (by a `ctl stop` or `ctl park` since) its reply's
# (owner question 63) IDLE with no map to watch between hunts: why, in words (the status's, the snapshot's; the wrong
# resolution's words after it while the client is so: `_ready_tick`)
NO_MAP = ("no map: no idle hunter, so the guard is blind (set [hunt] map and restart the agent, or hunt with "
          "--map)")
# (a hunt that names no map with none between hunts) its refusal: [hunt] map is read at the agent's start alone (owner
# question 56)
NO_MAP_TO_HUNT = "no map to hunt: give --map, or set [hunt] map and restart the agent"
# (by the halt the agent came to since: a Lie Detector, the Truth Booth, an error, the hard stop) the log's: it never
# starts on its own after one, the person `ctl hunt`s again once it's over
DROPPED = "the hunt asked for while the game was away dropped: halted since"
OVERTAKEN = "overtaken by the hard stop"  # what a command posted before a hard stop and not taken yet is told
# What a `ctl hunt` asked for while another hasn't started yet (waiting for the loop or for the game) is told: one hunt
# at a time, so none starts after the first is over, whatever ended it (`ctl stop`, a safety stop)
ONE_HUNT = "a hunt asked for before this one goes first: one hunt at a time (`ctl stop` ends it)"
# What a `ctl resume` posted halted and queued behind a `ctl hunt` the loop starts (from an error's halt) is told as
# that hunt starts: the halt it was asked for is over, and it's kept for none after it (`_resume_posted`)
RESUME_HUNTED = "nothing to resume: a hunt asked before it starts now (the halt it was asked for is over)"
# What a `ctl hunt` asked for while a session parks her at its end (its time up's park, a stop's retreat: a safety
# stop's among them, decision 4) is told: that park is the session's, never cancelled for another hunt
SESSION_ENDING = ("a hunt's end, its park or a stop's retreat, is that hunt's own: ask again once it's over "
                  "(`ctl stop` ends it where she is)")
# A held hunt's stop (Stop's `held`: the command that asked the hunt and held it, `tour --loop`, ended by Ctrl+C,
# Ctrl+Break, its console's close, no reply in time): who asked it, in words; what a hunt it names that comes after it
# is told (it reached the agent first, on a connection of its own: the review of C29); and how many such names are
# kept for that (`_ended_holds`)
HELD_BY = "`tour --loop`'s end"
HELD_GONE = "the command that asked it (`tour --loop`) has ended: the hunt not started"
HELD_KEPT = 32
# A look with nothing to act on for the game away, by its fault's kind (perception.framecheck.Problem.kind), in words:
# her hunt stands still in its segment meanwhile (Senses.regain), its status "waiting for the game (<these>)"; "size"
# at the wrong resolution in its own words (`_hunt_wrong`), and so the game behind or minimized where its window was
# last read so
GAME_AWAY = {"gone": "no game window", "minimized": "the game is minimized", "offscreen": "the game is partly off the "
             "screen", "size": "the game's client is another size", "window": "the game isn't in front"}
# ... and why her looks don't bring the game back there (the agent's gate, `front_refused`, after the wrong resolution's
# words: the audit of run K found a minimized game restored over the person's window by her looks there, again and
# again, though nothing could come of it)
HUNT_WRONG_HELD = "her hunt stands still, and her looks don't bring the game back at it"
READ_AT_START = object()  # (Supervisor's `previous` by default) the crash marker before read from its file at the start
LIE_DETECTOR_EXIT = 3  # (`ctl hunt --wait`) the exit code after a Lie Detector that ended the hunt: gamelab.__main__'s
FAILED_EXIT = 1        # ... after a hunt that failed (its stack not built, the game gone, anything else it raised)
# (the owner's answer 2 of 2026-11-19) A hunt the game was sent behind too often in (FrontWatch): its page's title, and
# what the agent's status says while nothing brings the game forward after it (FrontWatch.held: its gate, until `ctl
# hunt`), and its page's words, with why (`_taken_over`, `_taken_waiting`)
TAKEN_TITLE = "MapleStory: the hunt was taken over"
FRONT_HELD = "nothing brings the game forward until `ctl hunt`"
TAKEN_PAGE = "The hunt is over: {why}, so someone is using the PC. She stays where she is, and " + FRONT_HELD + "."
# ... and what a takeover in a hunt's resume's wait after a Lie Detector adds, said and paged, where it left that Lie
# Detector's pass dialog not seen gone (`_taken_waiting`: the agent waits on it with no bound then, no page of its own
# coming, the review of 43363950)
TAKEN_DIALOG = ("the Lie Detector's pass dialog wasn't seen gone: close it at the game; every park of hers waits till "
                "a look has it not up")
# (a hunt's resume's wait after a Lie Detector, from the agent's own bring-forward to look at its pass dialog on, its
# losses counted as while she hunts: FrontWatch.count; the call stated to the owner with run J's hand-off, (ii)) what
# HALTED's why adds meanwhile (`ctl status`), by the session's policy (none with [hunt] focus_losses 0: never ended so)
RESUME_LOSSES = ("each send-behind of the game is a loss now (the agent has brought it to the front): {losses} within "
                 "{window:g} s end the hunt as taken over")
# Why no park is wanted at the clear of a Lie Detector a session ended in (`_cleared`), by how it ended: left
# unanswered, or taken over (the person has the PC)
UNANSWERED_NO_PARK = "she may not be where she was"
TAKEN_NO_PARK = "the hunt was taken over: she's the person's"
# (the gate's quiet rule asked with `own`, the s since a size fix's last Alt+Enter was answered:
# control.window_size._press) an input up to this much past that answer is still taken for those keys: Windows tells
# its last input in GetTickCount's steps (as behavior.guard's look allows for), and the keys go just before the answer
OWN_KEYS_SLACK_S = 0.05
# (the window fix's hold of twice guard.BACK_S after the game's return, the person's: `own_return`) s from a `ctl stop
# --quit`'s own bring-forward within which the guard's looks at her input, every TICK_S, see the game come back for it:
# a return they see later is someone's
OWN_RETURN_S = 1.0
# (a resume after an answered Lie Detector, with the game behind or minimized: `_resume_waits`) HALTED's why meanwhile,
# then ": <why it waits>"
RESUME_WAITS = "the hunt waits to resume"
HALTED_WHY = "the hunt waits on the Lie Detector"  # (HALTED inside a session, on the Lie Detector) its why
# (the owner's answer 3 of 2026-11-22) The Lie Detector's alarm come as a hunt's stack was built at its start: one
# during the hunt, not a failed start (run_session's `_start_alarmed`); what the hunt's reply says then
# (`_hunt_alarmed`)
START_ALARMED = "the Lie Detector came as the hunt started"


class GameAway(RuntimeError):
    """Her idle hunter's build (`build`) found the game away (minimized: agent.host.unminimized, and its eyes' own look,
    gamelab.__main__._game_geometry's, which neither brings it back nor waits for it there): a wait, not a failure, so
    it's tried again at the next tick that finds the game there, with no BUILD_AGAIN_S (`_idle_hunter`). Its words are
    why the agent waits."""


def alert_of(stop: HuntStop) -> str:
    """The kind of alert `stop`'s page is (ALERT_OF)."""
    return ALERT_OF.get(stop.event, "hunt_stop")


def idle_yours(never: str) -> str:
    """(HALTED's why after a Lie Detector with nothing else waiting on it, its pass dialog not known: Supervisor
    ._lie_why) What it adds where the agent's own look at that dialog can't come in that halt (`never`, why:
    Supervisor._idle_never), in place of IDLE_LOOK: that it doesn't, why, and what's the person's then, true whatever
    the game's view (in front at another size too)."""
    return f"{IDLE_NEVER} ({never}): with the game behind or minimized, bring it to the front yourself"


def dialog_page_yours(never: str) -> str:
    """(the pass dialog's page PASS_DIALOG_S after the clear, as `idle_yours`: Supervisor._dialog_holds) Its words in
    place of DIALOG_PAGE_IDLE where the agent's own look can't come (`never`, why)."""
    return (f"whether the pass's dialog is still up isn't known ({NOT_SEEN_IN_FRONT}), and {IDLE_NEVER} ({never}): "
            "bring it to the front yourself if it's behind or minimized, close the dialog at the game if it's up, and "
            "leave the game in front with its client at 1366x768; nothing moves her till it's seen gone")


def hunt_exit(session: HuntSession, error: BaseException | None = None) -> int:
    """The exit code `tour --loop` had for how `session` ended (`error`: what its run raised; `ctl hunt --wait` exits
    with it, as gamelab.__main__'s main did), by why it's over (its first reason: Over): 0 its time up;
    LIE_DETECTOR_EXIT after a Lie Detector that ended it (answered with no resume, left unanswered, the Truth Booth); a
    stop's own (Over.SAFETY_STOP, Over.STOP: behavior.safety.HuntStop.exit_code, the safety stop's 4, out of darts' 5, a
    key check's 6, the stat window's 7, out of MP's 8), a hard stop or the agent's end come in its retreat since
    changing nothing (`tour --loop` raised the stop again after its retreat, whatever came of that); a stop asked's 9
    (Over.STOPPED: `ctl stop`, while halted too, and a hard stop that ended its segment or came before one; and a hunt
    taken over, Over.TAKEN_OVER: a stop by hand, the person's); FAILED_EXIT for a failure (its stack not built, at its
    start, a resume or its start again, the game gone, anything else raised). A Lie Detector as its stack was built at
    its start is none (the owner's answer 3 of 2026-11-22): one during the hunt, whose end it is as for any
    (run_session: 0 its time up after its start again, or too little time left at its clear for one; LIE_DETECTOR_EXIT
    with none, resume off, left unanswered or the Truth Booth; 9 stopped in its wait)."""
    over = session.over
    if error is not None or over in (Over.ERROR, Over.GAME_GONE, Over.BUILD_FAILED):
        return FAILED_EXIT
    if over in (Over.LIE_DETECTOR, Over.TRUTH_BOOTH, Over.UNANSWERED):
        return LIE_DETECTOR_EXIT
    end = session.segments[-1].end if session.segments else None
    if over in (Over.SAFETY_STOP, Over.STOP) and isinstance(end, HuntStopped):
        return end.stop.exit_code
    if over in (Over.STOPPED, Over.TAKEN_OVER):  # (a hunt taken over: a stop by hand, the person's)
        return StopAsked.exit_code
    return 0


# --- the commands (the control pipe's, `ctl`'s; the agent process's) -----------------------------------------------

@dataclass(frozen=True)
class Hunt:
    """`ctl hunt`: a hunt session by `policy` (agent.session.HuntPolicy; its map 0: the agent's map). `held`: the name
    the command that holds it gave it (`tour --loop`'s: agent.ctl._held), which that command's end's stop names (Stop's
    `held`); None: none."""
    policy: HuntPolicy
    held: str | None = None


@dataclass(frozen=True)
class Stop:
    """`ctl stop`: the hunt stops and she parks, or the park or retreat running stops where she is (see the top).
    `now` (`ctl stop --now`, `stop-player`): the hard stop, every plan cut at once, she goes nowhere, and nothing is
    sent until `ctl resume`. `by`: who asked (a hard stop's default: CTL_STOP_NOW; a held stop's: HELD_BY). `held`
    (`tour --loop` ended: agent.ctl._stop_held): the stop of the hunt so named alone, with no park of the agent's own
    (`_held_posted`). `quit` (`ctl stop --quit`: agent.main.Agent._post, which asks the agent's end once it's
    answered): she parks first whenever she can be parked, the park or the retreat running let end, the agent bringing
    the game to the front itself from IDLE or WAITING at once where it's behind, in front already once nobody has used
    the keyboard or mouse for FRONT_QUIET_S (`_on_quit`), and its reply says plainly what's left (`_quit_answer`).
    `restart` (with `quit`: `run --restart`'s, by RUN_RESTART): the agent ends at once, with no park of its own and no
    wait for the game, the park it wants passed to the new agent (`_restart_ends`); what moves her as it comes, and a
    Lie Detector under way, are over first. `next_map`, `next_guard` (with `restart`: the restart's request's, as that
    command resolves them, agent.main's `_next_agent`): the map the new agent will watch between hunts and its guard's
    mode (None: not told); where that agent won't take over the park this one would pass it (another map than the one
    she's on here, its guard off or on alert only, either not told), the restart is taken as a quit, its `restart`
    dropped, `by` kept: she parks first by the quit's rule, then the agent ends (`_first_park`: the owner's answer 2 of
    2026-11-25)."""
    now: bool = False
    by: str = CTL_STOP
    held: str | None = None
    quit: bool = False
    restart: bool = False
    next_map: int | None = None
    next_guard: str | None = None


@dataclass(frozen=True)
class Park:
    """`ctl park`: she parks now (from IDLE, or HALTED on an error), or once the game is back (a park wanted); a hunt
    asked for while the game was away withdrawn."""
    by: str = CTL_PARK


@dataclass(frozen=True)
class Guard:
    """`ctl guard [mode]`: lab/settings.toml's [guard] mode set (gamelab.settings.save), or said (None)."""
    mode: str | None = None


@dataclass(frozen=True)
class Status:
    """`ctl status`: the agent's snapshot, at once."""


@dataclass(frozen=True)
class Resume:
    """`ctl resume [--map M]`: out of HALTED (stopped by hand; the Truth Booth once its alarm is cleared, on map M:
    she may be on another; an error), to WAITING, then IDLE."""
    map_id: int | None = None


@dataclass(frozen=True)
class HardStop:
    """The agent process's hard stop (its player stopped by a lab/STOP it didn't write): as `Stop(now=True)`."""
    by: str


class Ticket:
    """A command posted (Supervisor.submit) and its reply once there is one: `wait`, from any thread. A hunt's also
    has the number its session has once it's known as running (`hunt`: the snapshot's last_hunt `n` at its end), and
    whether it was withdrawn, not taken by the time its reply was waited for (Supervisor._hunt_unanswered: never
    started after that). A `run --restart`'s taken as a quit, parking her first (Supervisor._first_park, `_takes_over`),
    has why its own new agent won't take her park over (`wont`; None: it would, another `run --restart`'s won't), which
    its reply says (`_quit_answer`)."""

    def __init__(self, cmd):
        self.cmd = cmd
        self.reply: Reply | None = None
        self.hunt: int | None = None
        self.withdrawn = False
        self.wont: str | None = None
        self._done = threading.Event()

    def answer(self, reply: Reply) -> None:
        """Its reply (the first one given: the rest are dropped)."""
        if not self._done.is_set():
            self.reply = reply
            self._done.set()

    @property
    def answered(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: float | None = None) -> Reply | None:
        """Its reply, waited for `timeout` s at most; None if it has none yet."""
        self._done.wait(timeout)
        return self.reply


@dataclass
class _QuitWait:
    """A `ctl stop --quit` taken IDLE or WAITING (Supervisor._on_quit, answered at once where the guard knows she's
    parked: `_quit_known`; halted on the Lie Detector or on an error too), waiting again once a park or retreat made or
    let run for it came out short for the game not in front (`_quit_after`, `_quit_again`), or waiting out the Lie
    Detector come in it (`_quit_after`, `_quit_tick`): its tickets (its own, and each stop or park that waits with it:
    `_quit_posted`, and a plain `ctl stop` that stopped her park or retreat inside it: `_stop_posted`; those told so at
    once before its end keep that reply, `_with_quit`), when its wait is over (`until`, the ports' monotonic:
    QUIT_WAIT_S from when the quit was taken or the Lie Detector it waited out was over, `_quit_at`; none while it waits
    one out), what its reply adds (`more`: a hunt asked for while the game was away withdrawn), whether her park for it
    runs (`parking`), and how her last retreat or park had come out as it was taken (`since`: the Supervisor's
    last_outcome then, so its reply tells one made since, `_left`). The owner's answer 1 of 2026-11-24: whether it waits
    out the Lie Detector now (`lie`: halted on it, or its alarm up, no countdown meanwhile, the agent halted on it next,
    or as at a clear of its own with that alarm gone first, `_lie_gone`; `told`, said so; its wait after it, `until`
    again, is as its first); whether an error's halt has been lifted for it once (`lifted`: as `ctl park` lifts one);
    and whether it's `run --restart`'s (`restart`: the agent ends at once once what it waits out is over, no park of its
    own, `_restart_ends`; a restart posted in a quit's wait makes it so, `_quit_posted`). The owner's answer 3 of
    2026-11-25: when the agent last brought the game to the front itself in it, taken for its own (`brought_at`, the
    ports' monotonic: the game seen out of the front as it began, nobody's input in it, `_quit_front`; her park at once
    then, no quiet rule, while nobody has used the keyboard or mouse since, `_brought`; None, none, or the game seen out
    of the front by the agent's own look since, `_quit_front`: Windows' word of another foreground since leaves it as
    it is, Supervisor.foreground moving `_front_left` past it, which `_brought` checks it against), and whether it's its
    wait again after a Lie Detector it waited out (`after`, `_quit_lie_over`: her park by its quiet rule whoever
    brought the game forward, the owner's option B of 2026-11-24's second round)."""
    tickets: list
    until: float
    more: str = ""
    parking: bool = False
    since: object = None
    lie: bool = False
    told: bool = False
    lifted: bool = False
    restart: bool = False
    brought_at: float | None = None
    after: bool = False


class _Quiet:
    """(a `ctl stop --quit`'s or `run --restart`'s wait, from its taking: the owner's answers (b) of 2026-11-24's third
    round and option B of its second round) Someone's last keyboard or mouse input, from Windows' last input as the
    agent samples it at every tick, halted on a Lie Detector too, and at every look of a hunt's wait on one (`observe`:
    Supervisor._drain), and between them every QUIET_LOOK_S while one of the agent's own Lie Detector clicks may be
    played (halted on a Lie Detector: Supervisor._nap, kept, told at the next tick's look), each new input told for the
    agent's own or someone's once, oldest first: the window fix's
    Alt+Enter in that wait (`keys`: from its try's start to its last press answered, OWN_KEYS_SLACK_S past it), or one
    of the agent's own Lie Detector clicks the key player's log has (the Violetta watcher's pass's OK, an answer's;
    `clicks`, each line's whole-second stamp dated, and when it was written where that's known, read as the log's last
    line: the file's last write, kept from then on, `written`; none written before the wait began, so none of a day
    before either). A click is played as a pointer's trail, then the button down and up (CLICK_S from its first move to
    its release), so Windows' last input moves several times through it, each tick seeing one: the inputs seen within
    CLICK_S before its release (`_spans`: the newest input seen no later than its line was written, OWN_KEYS_SLACK_S
    past it, Windows telling its last input in GetTickCount's steps, and no sooner than CLICK_WRITE_S before that write)
    are that click's where they fit its own events (`_fits`: its release, its press HOLD_S before it within
    STEP_S, its trail's moves before that from its first input on, each seen with the pointer still moving at
    the look before, `still`), Windows' last input telling its own time in GetTickCount's steps, and only where nobody
    had used either for FRONT_QUIET_S before it (someone at it then may have touched it right before the click, which
    Windows' one last input hides: then it counts as theirs, as do the rest of that click's); where they don't fit (one
    before its press seen after a look that had the pointer still, or past the press but the release, or a press
    Windows' steps put further off than STEP_S), the click can't be told from someone's touch, so every input of
    it is someone's (fail closed). An input past a click's line's write is someone's, as is one whose click's line was
    never read as the log's last (its write not known: fail closed), or one seen once that click's inputs were told
    (each click's span once: no second release of it); one not told yet (its click's line is written as
    its plan ends) waits for it, someone's till it is told, CLICK_LINE_S at most, or till a click's line after it is
    read with no span of its own for it. A touch amid the trail's moves, or one hidden by the click's next input before
    any look saw it (Windows tells one last input), can't be told at all; nor, looked at every QUIET_LOOK_S then, one
    between the trail's end and the press with no look between them that saw the pointer still (one within TRAIL_GAP_S
    and a look's interval of the trail's end), nor one within a look's interval after the release by its line's write
    (taken for the release), nor, within STEP_S, one where its press falls (taken for the press) or one HOLD_S after
    the true release with a look between them that saw that release, its line written by then (the touch taken for the
    release, the true release for the press): each is taken for the click (the reviews of cf1c4bfc and 27904200; the
    audit of run J found the looks every TICK_S alone leaving a quarter of a second for the first two). `last()`:
    someone's last input (the monotonic clock's; None, none seen). The review of S1Z-ld-dialog found the watcher's late
    OK click and every input up to KEY_SLACK_S past its stamp taken for the agent's own, the person's inputs before it
    hidden by it, nothing sampling them while the quit waited the Lie Detector out: she parked 2.4 s after the person's
    last touch; the review of its fixes, a touch of the person's right after the click, in the tick it was played in,
    taken for the click it hid, the input being within a second of its stamp: she parked 2.1 s after it; the review of
    S1Z-ld-dialog's last version, each click taken as one input: its trail's first move, seen before its line, told
    someone's as its next was seen, and the click's own last input with it, so she parked 10 s after the agent's own
    click; the review of 126edf74, a touch seen anywhere in a click's span taken for the click (between its trail's end
    and its press, or its release and its line's write, the touch then taken for the release): she parked 2-3 s after
    the touch; and the review of 27904200, its press's slot OWN_KEYS_SLACK_S wide, so a touch within 50 ms of where
    the press falls, or 30-130 ms after the true release, was taken for the click though said to fail closed."""

    def __init__(self, began: float):
        self.began = began  # (wall time) when the wait began: no click's line from before then is the agent's now
        self.someone: float | None = None  # someone's last input (monotonic)
        self.newest: float | None = None   # the newest input seen
        self.pending: list[float] = []     # the inputs seen not told yet whose, oldest first (monotonic)
        self.still: set[float] = set()     # ... those seen at a look after one that had the pointer still
        self.seen: tuple[float, float] | None = None  # the last look: when (monotonic), Windows' last input's age then
        self.keys: tuple[float, float] | None = None  # the window fix's last try in the wait: its start, last answer
        self.written: dict[float, float] = {}  # (wall time) when each click's line was written, by its stamp, as read
        self.used: set[float] = set()  # ... and those whose inputs were told (`_spans`: a click's once)

    def observe(self, now: float, wall: float, age: float,
                clicks: Callable[[], list[tuple[float, float | None]]], tell: bool = True) -> None:
        """Windows' last input `age` s before `now` (the monotonic clock's; `wall` the wall clock's now): kept if it's
        new (more than STEP_S past the newest seen: two reads of one input at two looks differ by less; the review of
        27904200 found OWN_KEYS_SLACK_S here, a touch up to 50 ms past the agent's own click's release read as that
        release), with whether the pointer may have been still at the look before (`still`: Windows' last input
        TRAIL_GAP_S old or more then, that look two ticks or more before, or none: no trail of a click moving then), and
        those not told yet told once they can be (`clicks()`: the dated Lie Detector clicks of the agent's own, each
        with when its line was written where that's known, read only for one that may be a click's), but `tell` False
        (a look between the agent's ticks, every QUIET_LOOK_S while a click may be played: Supervisor._nap): kept alone,
        told at the next look that tells (the key player's log not read at each)."""
        at = now - age
        if self.newest is None or at > self.newest + STEP_S:  # (a new one: two reads of one differ by less)
            self.newest = at
            self.pending.append(at)
            seen = self.seen
            if seen is None or seen[1] >= TRAIL_GAP_S or now - seen[0] >= 2 * TICK_S:
                self.still.add(at)
        self.seen = (now, age)
        if self.pending and tell:
            self._tell(now, wall - now, clicks)

    def _tell(self, now: float, offset: float, clicks: Callable[[], list[tuple[float, float | None]]]) -> None:
        """Each input not told yet told whose, oldest first, where it can be (`offset`: the wall clock less the
        monotonic one)."""
        keys = self.keys
        pending = [at for at in self.pending  # (the window fix's own keys aside: the agent's)
                   if keys is None or not keys[0] - OWN_KEYS_SLACK_S <= at <= keys[1] + OWN_KEYS_SLACK_S]
        spans, kept = None, []
        for at in pending:
            if self.someone is None or at - self.someone < FRONT_QUIET_S:  # (someone at it within FRONT_QUIET_S
                self._someones(at)                                        # before it, or nothing known before it:
                continue                                                  # theirs, whatever it is)
            if spans is None:
                spans = self._spans(pending, offset, clicks)
            fit = next((fits for start, release, fits in spans if start <= at + offset <= release), None)
            if fit is not None:  # (a click's of the agent's own; one whose inputs don't fit its own events can't be
                if not fit:      # told from someone's touch: someone's, every input of it)
                    self._someones(at)
                continue
            if now - at >= CLICK_LINE_S or any(start > at + offset for start, _, _ in spans):
                self._someones(at)  # (no click's line for it in time, or one read after it: someone's)
                continue
            kept.append(at)
        self.pending = kept
        self.still.intersection_update(kept)

    def _someones(self, at: float) -> None:
        self.someone = at if self.someone is None else max(self.someone, at)

    def _spans(self, pending: list[float], offset: float,
               clicks: Callable[[], list[tuple[float, float | None]]]) -> list[tuple[float, float, bool]]:
        """The wall times each of the agent's own Lie Detector clicks played since the wait began spans, its line's
        write known: from CLICK_S before its release (OWN_KEYS_SLACK_S more) to it, its release the newest input of
        `pending` (not told yet) seen no later than that write (OWN_KEYS_SLACK_S past it) and no sooner than
        CLICK_WRITE_S before it (none such: no input of its seen, none taken for it); with whether the inputs seen in
        it fit that click's own events (`_fits`). Each click's span once (`used`: its inputs are all told in the
        `_tell` that asked it), so a touch seen once they were told, up to OWN_KEYS_SLACK_S past its line's write, is no
        second release of it, someone's (the review of 27904200)."""
        spans = []
        for click, written in clicks():
            if written is not None:  # (read as the log's last line: kept, a line after it hides it then)
                self.written.setdefault(click, written)
            written = self.written.get(click)
            if written is None or written < self.began or click in self.used:
                continue
            release = max((at for at in pending if at + offset <= written + OWN_KEYS_SLACK_S), default=None)
            if release is not None and release + offset >= written - CLICK_WRITE_S:
                start = release + offset - CLICK_S - OWN_KEYS_SLACK_S
                inside = [at for at in pending if start <= at + offset and at <= release]
                spans.append((start, release + offset, self._fits(inside, release)))
                self.used.add(click)
        return spans

    def _fits(self, inputs: list[float], release: float) -> bool:
        """Whether the inputs seen in one of the agent's own clicks' span (oldest first, the monotonic clock's;
        `release` the last) fit that click's own events as the key player plays them (control.client._lie_click_events):
        its release; its press HOLD_S before it (STEP_S either way: one of Windows' steps); and before that its
        pointer's trail, which moves from its first input seen on (the trail's first move, or its press or release
        where no move of it was seen), every input of it after the first seen at a look whose look before had the
        pointer still moving (not `still`: the trail's moves seldom TRAIL_GAP_S apart while it moves). Not: an input
        between the press and the release, or one seen after a look that had the pointer still (the trail over by then:
        someone's touch between the trail's end and the press, sampled there, where such a look came between them; or
        the true release seen before a touch taken for the release, the press not HOLD_S before that touch), so the
        input taken for its release may be that touch (`_tell`: every input of it someone's); nor so a press of its own
        that Windows' steps put further off than STEP_S (fail closed). A touch with no such look before it fits as
        a move of the trail, or as the release; one within STEP_S of where the press falls, or HOLD_S after the
        true release, as the press (`_Quiet`, STEP_S: the review of 27904200 found both with OWN_KEYS_SLACK_S for
        it, a touch 30-130 ms after the release among them)."""
        press = release - HOLD_S
        for i, at in enumerate(inputs):
            if at == release or abs(at - press) <= STEP_S:
                continue
            if at > press - STEP_S or (i > 0 and at in self.still):
                return False
        return True

    def last(self) -> float | None:
        """Someone's last input (the monotonic clock's), those not told yet among it; None: none seen."""
        times = [t for t in (self.someone, *self.pending) if t is not None]
        return max(times) if times else None


# --- what it runs -----------------------------------------------------------------------------------------------

class Activity(Protocol):
    """What the Supervisor runs: `run()` (what it returns is the activity's end; what it raises ends it too), with the
    `hunter` that knows her map (its senses, danger model, actions and log: her retreat's), its telemetry command's
    `name` (tour, hunt-kill, hunt-clear, nav, nav-walk, nav-park), whether she's to be parked at its time up
    (`parks_at_end`: a hunt session's segment, a park of the agent's own; an activity that parks her does so itself),
    and the `rng` her retreat's trips go by (None: the navigator's own)."""
    name: str
    hunter: object
    parks_at_end: bool
    rng: random.Random | None

    def run(self) -> object: ...


@dataclass
class FnActivity:
    """An Activity that runs `fn()`: a dev command's body, a scenario's hunt."""
    name: str
    hunter: object
    fn: Callable[[], object]
    parks_at_end: bool = False
    rng: random.Random | None = None

    def run(self) -> object:
        return self.fn()


@dataclass
class ParkActivity:
    """A park of the agent's own (`ctl park`, `ctl stop` with no hunt running, the guard's, after a hunt that failed),
    as an Activity: nothing to run, its end (a TimeUp) the park (`parks_at_end`: PARK's terms), on `hunter` (her idle
    one), for `by` (Outcome.by), its park wanted `urgent` if she isn't there (after a failure)."""
    hunter: object
    by: str
    urgent: bool = False
    name: str = PARK_RECORD
    parks_at_end: bool = True
    rng: random.Random | None = None

    def run(self) -> TimeUp:
        return TimeUp(None)


@dataclass
class RetreatActivity:
    """Her retreat from the Lie Detector with no hunt running (its warning seen while the agent idles), as an Activity:
    its run ends on the alarm (client.LieDetectorAlarm with no payload: her window the alarm file's), so its end is the
    Lie Detector's retreat, on `hunter` (her idle one)."""
    hunter: object
    name: str = RETREAT_NAME
    parks_at_end: bool = False
    rng: random.Random | None = None

    def run(self) -> object:
        raise client.LieDetectorAlarm("the Lie Detector alarm is up, no hunt running")


@dataclass
class Done:
    """What an activity's end came to (Supervisor.done): her retreat (None: none was made, it failed, it was blocked,
    nothing sent for it as its cancel, the ports, its sighting's time or a test seen in its cycle stood in the way, or
    the activity ended by itself; a Retreat that sent nothing when her Lie Detector window wasn't known, was over or
    closed: its `result` says which), what came of keeping the recording after a stop that keeps it (`kept`:
    what the log said; None: none), and the end itself (`end`: what its run returned, or what it raised, raised
    again). `made`: each retreat made at that end in turn, with for whom (`retreat` the last): two when the Lie
    Detector's alarm ended a park or a stop's retreat of the agent's and hers from it followed."""
    retreat: Retreat | None = None
    kept: str | None = None
    end: object = None
    made: list = dataclasses.field(default_factory=list, compare=False, repr=False)


@dataclass
class Driver:
    """What her retreat drives her by (behavior.retreat.retreat_to_safety's `session`): the activity's hunter, the log
    and rng her trips go by (None: the hunter's log, the navigator's own rng), and the ports it asks first."""
    hunter: object
    log: Callable[[str], None] | None
    rng: random.Random | None
    ports: object


def outcome_of(out: Retreat | None) -> Outcome:
    """A retreat as its Outcome (behavior.retreat.retreat_to_safety's), `retreat` the whole record; None: none made."""
    if out is None:
        return Outcome(False, None, "no retreat", None)
    return Outcome(out.there(), out.place, out.result, out.took, out)


def telemetry_activity(name: str, map_id: int | None, log: Callable[[str], None] = print):
    """An agent activity's own telemetry file (lab/telemetry/<stamp>-<name>.jsonl), as gamelab.__main__._record starts a
    command's: its `session` record with the map, the command's name as before (`tour` a hunt's segment, which
    analysis.walkfit picks; `nav-park` a park of the agent's own; `pet` an idle stretch), mode live, her physics as the
    run plans her moves and the stance switches; no gc report of its own (the agent starts that once:
    gcstats.report_every). In telemetry.FOLDER as it is at the call (record_to's default is the folder as it was at its
    import). The file (None: not written, telemetry.record_to said why)."""
    from ..attack.stance import aside_on, hop_on
    from ..motion import physics
    path = telemetry.record_to(name, telemetry.FOLDER)
    telemetry.emit("session", map=map_id, command=name, mode="live", physics=physics.record(), jump_aside=aside_on(),
                   hop_up=hop_on())
    log(f"telemetry: {path} (watch it with `python -m gamelab minimap`)")
    return path


class Supervisor:
    """Runs an activity and handles its end, a hunt session, or the agent (see the top). `ports`: what it knows of the
    world outside a hunt and whom it pages through (agent.ports.Ports). `on_outcome(outcome, by)`: how her retreat came
    out (`last_outcome`: an Outcome, its Retreat with it) and for whom ("the Lie Detector", the stop), told; None:
    nobody (no file). The rest is the agent's loop's: `settings` (what lab/settings.toml says now: a callable giving
    gamelab.settings.Features; None: gamelab.settings.current), `agent` (the agent's own process, not a dev command's
    nor a test's: its objects frozen for the garbage collector once her first idle hunter is built), `log` (its own
    lines: run_once and run_session say nothing of their own), `build(map_id)` (her idle hunter on a map:
    agent.build.hunter_for, sending keys but not hunting, a minimized game not brought back; None: none), `session_for(
    policy)` (a hunt session: agent.session.HuntSession with agent.build.hunt_stack; None: no hunts), `features` (care
    features ticked between hunts: `tick(now)`, and the hooks `drain()`, `adopt(hunter)`, `parked(outcome, by)`,
    `on_start(marker)`, `hunt_began()`, `on_stood_down(by)` and `status()` where they have them: agent.care's),
    `by_hand()` (whether someone plays her now: the guard's check; None, or its answer None: not known, so no retreat of
    its own from the Lie Detector come while she idles or waits), `map_id` (the map it watches between hunts; None:
    lab/settings.toml's, gamelab.settings.resolve_map's at the loop's start, and with none no idle hunter),
    `telemetry(name, map_id)` (an idle stretch's and a park's own telemetry file: telemetry_activity; None: none) and
    `previous` (the crash marker of the agent before, as the agent's process read it before it wrote its own, None
    with none: the file's pid would be this process's by the loop's start, alive; READ_AT_START: the file's then)."""

    def __init__(self, ports, settings=None, *, agent: bool = False,
                 on_outcome: Callable[[Outcome, str], None] | None = None, log: Callable[[str], None] = print,
                 build: Callable[[int], object] | None = None,
                 session_for: Callable[[HuntPolicy], HuntSession] | None = None, features: Iterable = (),
                 by_hand: Callable[[], bool] | None = None, map_id: int | None = None,
                 telemetry: Callable[[str, int | None], object] | None = None, previous=READ_AT_START):
        self.ports, self.settings, self.agent = ports, settings, agent
        self.previous = previous  # (the crash marker before: `_start`)
        self.on_outcome, self.log = on_outcome, log
        self.done: Done | None = None  # what the last activity's end came to (run_once)
        self.last_outcome: Outcome | None = None  # how her last retreat came out, with its wall time and for whom
        # the park wanted since, if her last retreat didn't get her there (`wanted_park`), and the game's process it was
        # first wanted on (the loop's: its pid and when it started; None: no game window then, or not told)
        self._wanted_park: WantedPark | None = None
        self._wanted_on: tuple[int, int | None] | None = None
        self._part = ""  # (run_session) what part of a session runs now, for what fails in it: its log line
        self._on_build: Callable | None = None  # (run_session) told each stack a session builds: its hunter
        # --- the agent's loop's ---
        self.build, self.session_for, self.by_hand = build, session_for, by_hand
        self.features, self.map_id, self.telemetry = tuple(features), map_id, telemetry
        self.state: State = State.WAITING  # (run_once and run_session keep it too: no word of theirs)
        self.halt: Halt | None = None
        self.why: str | None = None       # why it waits, is halted or its hunt stands still, in words
        self.activity: str | None = None  # what runs: its telemetry name
        self.command: str | None = None   # who asked for it
        self.session: HuntSession | None = None  # the session running (the loop's), at most one
        self.hunts = 0                    # the sessions the loop ran (started, then over) ...
        self.last_hunt: dict | None = None  # ... and how the last one ended: its count, why, the exit code (hunt_exit)
        self.hunter = None                # her idle hunter: her parks' and an idle retreat's
        self.hunter_map: int | None = None  # ... the map it's on
        self._lock = threading.RLock()
        self._told: list | None = None  # (`_holding`'s hold) what each `_to` in it says, told once it's let go
        self._queue: deque[Ticket] = deque()  # commands the loop takes, in turn
        self._end_tickets: list[tuple[Ticket, Callable[[], Reply]]] = []  # answered at the running activity's end
        self._hard_tickets: list[Ticket] = []  # the hard stops' (answered once it's halted)
        self._cancel: Cancel | None = None  # the running retreat's or park's (a session's own)
        self._hard: str | None = None       # a hard stop asked, by whom, not handled yet
        self._quit: str | None = None       # the agent's end asked (shutdown), why
        self._quitting: _QuitWait | None = None  # a `ctl stop --quit` waiting for the game, or parking her for it ...
        self._taking_quit = False  # ... or being taken by the loop, its wait not made yet (`_on_quit`, `_quit_dropped`)
        self._fixing = False  # (`_quit_fix`) the window fix ticks in that wait: its Alt+Enter let through QUIT_HOLDS
        # (`_start`) the record of the alarm up as the agent started, the agent before's, which no key player of its own
        # clears (`_left_alarm`: that one alone, not a Lie Detector come later in its run)
        self._left_up: dict | None = None
        # (a `ctl stop --quit` taken: `_took_quit`) when, the ports' monotonic (its wait is QUIT_WAIT_S from then,
        # however much of it a park or retreat made or let run for it took) ...
        self._quit_at: float | None = None
        self._quit_since: Outcome | None = None  # ... and how her last retreat or park had come out then ...
        self._restarting = False  # ... and whether `run --restart` asked it (Stop's `restart`: no park, no wait) ...
        # ... or asked it as a quit, the new agent not taking her park over: why (`_first_park`: she parks first; the
        # first such why, the restart under way taken as a quit with it, `_as_quit`) ...
        self._first: str | None = None
        # ... and whether her hunt's stop asked by that restart, before it was taken so, asked no park of the agent's
        # own (agent.session.Stop.parks): she parks first once that hunt is over, from idle (`_quit_after`)
        self._first_after = False
        # (its wait: `_quit_front`) why she isn't parked yet, in words (None: nothing stands in the way), whether that's
        # the keyboard or mouse in use (KEPT_IN_USE at its end), and whether the game was in front then (the quiet rule
        # alone: UNTOLD_IN_FRONT at its end, not told) ...
        self._quit_why: str | None = None
        self._quit_in_use = self._quit_in_front = False
        # ... and the client's size in words where it's one the pass dialog isn't looked at, as its own wait read it
        # last (QUIT_SIZE: no bring-forward of the agent's own there, `_kept_size`, its rule then, `_size_rule`, the
        # game in front with nothing in the way too; QUIT_SIZE_END at its end, the game behind) ...
        self._quit_size: str | None = None
        self._quit_fronts = 0  # ... and how often the agent brought the game forward for it (SENT_BEHIND) ...
        self._own_keys_at: float | None = None  # ... and when the window fix's last Alt+Enter in it was answered ...
        self._quiet: _Quiet | None = None  # ... and someone's last keyboard or mouse input in it (its own excepted)
        # (the agent's own look at the pass dialog after a Lie Detector, while it brings the game to the front for it:
        # a quit's or a restart's it waits out, `_quit_front`, a hunt's resume's, `_resume_front`, the agent's own
        # with none of those waiting on it, `_idle_front`) the gate lets it through RESTART_HOLDS for a restart's, and
        # holds it to the quiet rule at every look of its wait (`front_refused`)
        self._looking = False
        # (`_idle_front`) the clear its own looks are for (`_cleared_at`: a new clear has its own), how many it has
        # tried (IDLE_LOOKS at most: from the last on HALTED's why IDLE_SPENT, `_idle_tried`), when the last began
        # (monotonic: the next FRONT_QUIET_S after it at the soonest), and whether their end is paged (the game behind
        # or minimized again after them, DIALOG_PAGE_SPENT, or the clear's page at PASS_DIALOG_S then,
        # DIALOG_PAGE_TRIED: none more that clear)
        self._idle_look: tuple[float | None, int, float, bool] = (None, 0, float("-inf"), False)
        # (a `ctl stop --quit`'s own bring-forward, all through it: `_quit_front`, its park's, its look's, her hunt's
        # stop's; not `run --restart`'s look) the gate lets it through at once, its quiet rule aside (the owner's answer
        # 3 of 2026-11-25: `front_refused`) ...
        self._fronting = False
        # ... and when it last brought the game there taken for its own (monotonic: the game seen out of the front as
        # it began, nobody's input in it; not `run --restart`'s look, nor a hunt's resume's: `_quit_front`), the window
        # fix's hold after the game's return guard.BACK_S alone for it, not twice (`own_return`; the review of 11bc6e1f
        # found a resume's and a restart's look counted too, and a bring-forward that found the game in front already,
        # or came with someone's click, taken for the agent's own) ...
        self._own_front_at = float("-inf")
        # ... and when Windows last told the foreground wasn't the game (monotonic: `foreground`), so a return of the
        # game since the agent's own bring-forward is no longer the agent's (`_brought`, `own_return`)
        self._front_left = float("-inf")
        self._quit_said: str | None = None  # a `ctl stop --quit` answered: the agent's end next (`stopping`), by whom
        self._mark_lock = threading.Lock()  # (the crash marker's writes of the park kept: `_mark`, `_unkeep`)
        self._stood_down: str | None = None  # a park stopped by `ctl stop`, by whom: the guard stood down at its end
        self._park_stopped: str | None = None  # who stopped her last park by hand (`ctl stop`, a hunt asked), if anyone
        self._park_wanted: str | None = None  # a park asked for (request_park), by whom
        self._queued_hunt: Ticket | None = None  # a hunt asked for while the game wasn't there
        self._session_held: str | None = None  # the running session's hunt's name, held by its command (Hunt.held)
        # ... and the name of the one just over, from its session's end through what the agent does after it
        # (`_session_over`: the park after its failure, her retreat from the Lie Detector at its end), which its held
        # stop reaches too (`_held_posted`, `_to`)
        self._ended_held: str | None = None
        self._ended_holds: deque[str] = deque(maxlen=HELD_KEPT)  # the held hunts' names their stops have ended
        # (a session over in its wait on the Lie Detector once its alarm had cleared, or stopped there: _halted) the
        # cycle, for the agent's HALTED on it to wait out (`_take_cycle`; kept through a hard stop for its `ctl resume`,
        # `_own_cycle`), and for the replies at the session's end (`_said_wait_stopped`): its record, when the wait
        # began (wall time), when it cleared (None: its stop came with the alarm up at its last read, read once at the
        # agent's settle after the session, `_settle`, cleared then where it's gone)
        self._handed: tuple[dict | None, float, float | None] | None = None
        self._looping = False
        self._ran = False                   # (a tick) an activity ran
        # (HALTED on the Lie Detector, no session) why no park is wanted at its clear, in words (None: one is)
        self._no_park_after: str | None = None
        self._cycle_info: dict | None = None  # (HALTED on the Lie Detector) the alarm's record as last seen up ...
        self._cycle_began = 0.0             # ... when the agent halted on it (wall time) ...
        self._cycle_outcome: Outcome | None = None  # ... how her retreat in it came out (None: none made) ...
        self._cleared_at: float | None = None  # ... and when it cleared (monotonic) ...
        # ... and, its settle over, why it isn't over for her moves yet (its pass dialog not seen gone: `_cleared`;
        # None: it is, or not that far) ...
        self._dialog_why: str | None = None
        self._dialog_paged: float | None = None  # (`_dialog_holds`) the clear whose dialog still up was paged ...
        # ... and whether that cycle is under way still (from the halt on it to its end for her moves: `_cleared`), so
        # a hard stop's `ctl resume` once its clear was seen goes back to it, not IDLE (`_back_to_cycle`, `_settle`:
        # the review of S1Z-ld-dialog)
        self._in_cycle = False
        # (`pass_dialog_up`) the pass dialog seen up, not seen gone since: up still while the look is not known (the
        # game sent behind: the review of S1Z-ld-dialog found a hunt asked to wait for its close started then) ...
        self._dialog_was_up = False
        # ... and the last look that had it up in this Lie Detector's cycle (monotonic: an unmoved quit's,
        # `_unmoved_since`; dropped at a cycle's first read of its alarm up, `_alarm_read`, and followed while the agent
        # halts on it or a hunt waits on it, its alarm up too: `_halted_tick`, `_halted`), whether the last read of the
        # alarm had it up, whether a look has had it not up since the agent's start, since the Lie Detector's alarm was
        # last read up and since a key player was last down or held by a hard stop (`dialog_unsure`: her pet's keys wait
        # for one), and when that alarm or that player was last read so (monotonic) ...
        self._dialog_up_at: float | None = None
        self._alarm_was_up = False
        self._dialog_sure = False
        self._alarm_seen_at = float("-inf")
        # ... and when the agent last brought the game to the front itself (monotonic: a quit's, a look at the dialog
        # after a Lie Detector), no look before then saying anything of the dialog now, and whether one since has had
        # it not up (`_dialog_after_front`: her moves wait for one)
        self._fronted_at = float("-inf")
        self._front_clear = True
        # (`_quit_lie_over`, `_said_wait_quit`, `_session_over`, `_start`) a Lie Detector's pass dialog not seen gone as
        # the agent ends (a quit's or restart's bound, parked or not, or the agent's end in a hunt's wait on it: the
        # crash marker's `dialog`, marker.UNSEEN, apart from any park, as for the agent's end halted on a Lie Detector
        # whose cycle isn't over, `_kept_unseen`), or as the agent before ended (marker.unseen, `_start`), which holds
        # every park of hers till a look since this agent's start has the dialog not up
        # (`park_unseen`): the dialog's, not a park's (kept as the park wanted changes, a park's outcome and the
        # guard's note done among it: the review of 994b93f8 found it dropped with the park it was kept on, and the
        # guard's parks made into the dialog after a `ctl park`'s; the audit of run J, kept inside a kept park alone);
        # so too after a hunt taken over in its wait to resume with that dialog not seen gone (`_taken_waiting`), and
        # why, in words (`_unseen_words`: KEPT_UNSEEN, the agent before's; TAKEN_UNSEEN, that takeover's) ...
        self._park_unseen = False
        self._unseen_words = KEPT_UNSEEN
        # ... and none of it kept for the next start once the agent's end has found the hard stop's gate shut, or a hard
        # stop came as it ended (`_end`, `submit`: `_dialog_kept`, owner question 73, as no park is kept then)
        self._hard_end = False
        # ... and her retreat from a Lie Detector a quit waited out, its outcome, after which someone's input was seen
        # since its pass dialog's last sighting (`_quit_lie_over`: she may not be where it left her, `_left`)
        self._moved_since: Outcome | None = None
        self._build_at = float("-inf")      # when her idle hunter may be tried again (monotonic) ...
        self._build_why: str | None = None  # ... and why the last try failed (None once one builds her)
        # (a care feature's words, agent.care.WindowFeature's) what the person may do about her idle hunter's failed
        # build, added to the reply of a hunt asked for while the agent waits on it; None: nothing
        self.build_help: str | None = None
        self._frozen = False                # (`agent`) its objects frozen for the garbage collector, once
        self._locked_told = False           # the desktop locked, paged (once a lock)
        self._lock_look_at = float("-inf")  # (a hunt) when the desktop may be looked at again (monotonic)
        # (a hunt) what her hunt stands still for, while it does (`_hunt_waits`: the desktop locked, the game away, in
        # GAME_AWAY's words, the wrong resolution in its own; None once a look passes): what a stop asked of it waits on
        # (`_stop_waited_on`) ...
        self._stood_for: str | None = None
        self._stood_wrong = False  # ... and whether it stood still at the wrong resolution since (`_hunt_wrong`)
        self._recording: str | None = None  # the telemetry file the loop started last (its name)
        self._kept_awake = False            # the PC kept awake (a session running: _awake)
        self._said: set = set()             # (failures said once a kind)
        self._broke_told = False            # (the loop's own failure) paged in the state it's in (afresh at a change)
        self._pid, self._created, self._started = os.getpid(), None, None
        # The game sent behind while she hunts (the owner's answer 2 of 2026-11-19): told by the agent's desktop thread
        # (`foreground`), armed while a segment runs (`_segment`), a session's numbers at its start (`run_session`),
        # each loss's words saying how the game comes back (`_front_back`: at once while a quit's stop waits for it)
        self.front = FrontWatch(lambda: self.ports.clock.monotonic(), in_front=lambda: self.ports.window.in_front(),
                                on_taken=self._front_taken, say=self._front_said, back=self._front_back)
        # (run_session) a session's start built again after the Lie Detector at its start: the gate holds it to a
        # segment's rule all through (`front_refused`, `_start_again`), no loss counted
        self._again = False
        self._hunting: HuntSession | None = None  # the session run_session drives (a takeover asks its stop)
        # (a hunt queued in WAITING that lifted the front's hold: `_on_hunt`) its ticket and the hold's words, put back
        # if it never starts (`_put_back`)
        self._released: tuple[Ticket, str] | None = None

    @property
    def wanted_park(self) -> WantedPark | None:
        """The park wanted since, if her last retreat or park didn't get her there (WantedPark; None: none), the guard's
        to make (agent.care: its note), whoever set it."""
        return self._wanted_park

    @wanted_park.setter
    def wanted_park(self, park: WantedPark | None) -> None:
        """A park wanted, or none, set by anyone (the loop, the guard's want and its note done, a hunt's start): in the
        loop, the game's process asked as it's first wanted (`game_process`: its pid and when it started; None with
        no game window, or ports that don't tell), which the crash marker keeps with it for the agent's next start
        (`_kept`: marker.wanted) and the loop drops it on once the game is another (`_drop_relaunched`): the review of
        S1X-quit found the marker stamping the game's process at each write, a park wanted before a relaunch carried to
        the next start on the new game, where she's at login or in town. A Lie Detector's pass dialog not seen gone as
        the agent before ended holds every park of hers whatever is wanted since (`_park_unseen`, the dialog's:
        `park_unseen`; the review of 994b93f8 found it dropped here, the guard's parks made into the dialog after a `ctl
        park`'s)."""
        if park is not self._wanted_park:
            self._wanted_on = self.game_process() if park is not None and self._looping else None
        self._wanted_park = park

    # --- one activity and its end ----------------------------------------------------------------------------------

    def run_once(self, activity: Activity) -> Done:
        """Run `activity`, and its end (`_after`): what came of it is `self.done`, and returned; the Lie Detector alarm
        or a stop that ended it is raised again once it's handled (`self.done` set before), anything else it raises as
        it came. Its hunter is stoppable meanwhile (a stop's request: Hunter._stop_now), as before."""
        activity.hunter.stoppable = True
        self.done = None
        try:
            end = activity.run()
        except (client.LieDetectorAlarm, HuntStop) as e:
            try:
                self._after(e, activity)
            finally:
                self.ports.notifier.flush(FLUSH_S)
            raise
        self.done = Done(end=end)
        return self.done

    def _after(self, end: BaseException | TimeUp, activity: Activity, cancel: Cancel | None = None) -> None:
        """An activity's end by the Lie Detector alarm or a stop (`end`), handled as the top says, or a time up (a
        TimeUp: she parks, `_park`, if it's to be parked at its end); what came of it in `self.done`, `last_outcome` and
        `wanted_park`. `cancel` (a session's, a park's of the agent's own; None: none, run_once's) ends her retreat or
        park at her next look once it's set (behavior.retreat.retreat_to_safety); with one, the agent's, a park or a
        stop's retreat ends there too once the Lie Detector's alarm is up (retreat_to_safety's `alarm_ends`: the player
        takes its plans all through the alarm's window), and her retreat from it follows at once, with what's left of
        her window (`_lie_detector_next`: [SUP]'s PARKING row), before any page is waited for."""
        h = activity.hunter
        if isinstance(end, TimeUp):
            self.done = Done(end=end.report)
            if activity.parks_at_end:
                self._park(activity, cancel)
            return
        say, done = h.log, Done(end=end)
        self.done = done
        driver = Driver(h, None, getattr(activity, "rng", None), self.ports)
        stop = end if isinstance(end, HuntStop) else None
        if stop is not None:
            say(f"{stop.label}: {stop}. The hunt ends: {stop.ends}")
            telemetry.emit("event", kind=stop.event, text=str(stop))
            if (page := stop.page()) is not None:  # first: on the notifier's thread, her retreat not held up by it
                try:
                    self.ports.notifier.page(*page, True, alert_of(stop))
                except Exception as e:  # (a page lost never keeps her from her retreat)
                    say(f"page: not sent ({type(e).__name__}: {e}): {page[0]}")
        outcome, by = None, LIE_DETECTOR_BY if stop is None else str(stop)
        name = getattr(activity, "name", None)
        try:
            # the alarm first, whatever ended it: her retreat the Lie Detector's, within her window, nothing past it
            if stop is None or self.ports.alarm.info() is not None:
                by = LIE_DETECTOR_BY
                outcome = self._lie_detector_next(driver, name, cancel, getattr(end, "alarm", None))
            elif not stop.later:
                self._to(State.PARKING, cancel=cancel, activity=name)
                outcome = retreats.retreat_to_safety(driver, retreats.why_of(stop), cancel,
                                                     alarm_ends=cancel is not None)
                if self._alarm_since(cancel):  # (it came up meanwhile and ended her retreat: hers from it next)
                    self._came_out(outcome, by)
                    outcome, by = None, LIE_DETECTOR_BY
                    outcome = self._lie_detector_next(driver, name, cancel)
        except Exception as e:  # the alarm or the stop is what the activity stops on
            say(f"retreat: failed ({type(e).__name__}: {e})")
            outcome = Outcome(False, None, "her retreat failed", None)  # (its words the log's alone)
        finally:
            self._came_out(outcome or outcome_of(None), by)
            if stop is not None and stop.keep_s:
                done.kept = alarm.keep_recent(stop.keep_s, stop.event.replace("_", "-"))
                say(f"{stop.label}: {done.kept}")

    @staticmethod
    def _lie_detector(driver: Driver, payload: dict | None, cancel: Cancel | None = None) -> Outcome:
        """Her retreat from the Lie Detector, from its sighting, within her window as the player has it
        (behavior.retreat.lie_detector_window: from `payload`, the refusal's, else the alarm file's, polled for half a
        second at most): retreat_to_safety by lie_detector_terms, ended at her next look by `cancel` once it's set. With
        no window known she stays where she is, nothing sent (fail closed, as the player has it: a countdown whose start
        isn't known has no known end); with none left, or its test on screen, retreat's away says so and sends
        nothing."""
        log, label = driver.hunter.log, retreats.LIE_DETECTOR.label
        got = retreats.lie_detector_window(payload)
        if got is None:
            log(f"{label}: the Lie Detector's window isn't known: she stays where she is")
            return outcome_of(Retreat(0.0, result="its window not known"))
        seen, window_s, form, closed = got
        if window_s > 0:  # (none: away says so, "too late", and why: a test seen first, or on screen now)
            log(f"{label}: her window is {window_s:g} s from the sighting, the {form or 'Lie Detector'} seen first")
        return retreats.retreat_to_safety(driver, retreats.lie_detector_terms(window_s, form, closed), cancel,
                                          since=seen)

    def _park(self, activity: Activity, cancel: Cancel | None = None) -> None:
        """A park at an activity's end: a hunt session's segment's time up (from where its stand-by left her: for
        TIME_UP_BY), or a park of the agent's own (ParkActivity: for its `by`, its park wanted `urgent`):
        behavior.retreat.retreat_to_safety, PARK, ended at her next look by `cancel` once it's set, how it came out kept
        (`last_outcome`, `wanted_park` if she isn't there; `done.retreat`). With a cancel (the agent's), it ends there
        too once the Lie Detector's alarm is up, and if it moved her (not blocked: she was being driven), her retreat
        from it follows at once (`_lie_detector_next`), kept after it."""
        h, name = activity.hunter, getattr(activity, "name", None)
        driver = Driver(h, None, getattr(activity, "rng", None), self.ports)
        self._to(State.PARKING, cancel=cancel, activity=name, park=True)
        try:
            outcome = retreats.retreat_to_safety(driver, retreats.PARK, cancel, alarm_ends=cancel is not None)
        except Exception as e:  # (a park that fails is said; the session is over all the same)
            h.log(f"park: failed ({type(e).__name__}: {e})")
            outcome = Outcome(False, None, "her park failed", None)
        self._came_out(outcome, getattr(activity, "by", TIME_UP_BY), getattr(activity, "urgent", False))
        if outcome.retreat is not None and self._alarm_since(cancel):
            try:
                outcome = self._lie_detector_next(driver, name, cancel)
            except Exception as e:
                h.log(f"retreat: failed ({type(e).__name__}: {e})")
                outcome = Outcome(False, None, "her retreat failed", None)
            self._came_out(outcome, LIE_DETECTOR_BY)

    def _alarm_since(self, cancel: Cancel | None) -> bool:
        """(a park's or a stop's retreat's end, the agent's: a cancel given) Whether the Lie Detector's alarm is up now
        (it ended her park at her next look, or came up as it ended), nothing having asked her to stop meanwhile (its
        cancel set: a stop, a hunt asked for, a hard stop, the agent's end)."""
        return cancel is not None and not cancel.is_set() and self.ports.alarm.info() is not None

    def _lie_detector_next(self, driver: Driver, name: str | None, cancel: Cancel | None,
                           payload: dict | None = None) -> Outcome:
        """Her retreat from the Lie Detector as an activity's end (`_after`: with the refusal's `payload` if it carried
        one), or right after a park or a stop's retreat its alarm ended (`_alarm_since`): RETREATING, within what's left
        of her window (`_lie_detector`: the payload's, else the alarm file's), ended at her next look by `cancel` once
        it's set. None once its alarm's record has a test seen in its cycle after the warning it was first seen as
        (`_test_seen`, its forms: every input stops as a test shows, decision 1, and the file's window, the warning's,
        says nothing of it): said, nothing sent (blocked), as `_alarm_came` has it; it had started after a park the
        alarm ended and handed the player plans with the board seen (the review of S1S-stop). A test seen first opens
        no window: `_lie_detector` sends nothing, and says why. How it came out (the caller keeps it, for
        LIE_DETECTOR_BY)."""
        info = self.ports.alarm.info() or {}
        if (info.get("seen_first") or info.get("form")) in alarm.WARNING_LEAD_S and (test := _test_seen(info)):
            why = f"the {test} seen in its cycle already"
            driver.hunter.log(f"{retreats.LIE_DETECTOR.label}: nothing sent: {why}")
            return Outcome(False, None, f"blocked: {why}", 0.0)
        self._to(State.RETREATING, cancel=cancel, activity=name)
        return self._lie_detector(driver, payload, cancel)

    def _came_out(self, outcome: Outcome, by: str, urgent: bool = False) -> None:
        """How her retreat came out (`outcome`), for whom (`by`): `done.retreat`, `last_outcome` with its wall time
        (the ports' clock), a WantedPark unless she's there (none then; `urgent` after a failure; for whom it was,
        the Lie Detector's by LIE_DETECTOR_WANTED as after its clear), `on_outcome` told, and the features' `parked`
        (the guard's: how its own parks came out, pushed)."""
        now = self.ports.clock.time()
        if self.done is None:
            self.done = Done()
        self.done.retreat = outcome.retreat
        if outcome.retreat is not None:
            self.done.made.append((by, outcome.retreat))
        self.last_outcome = dataclasses.replace(outcome, t=now, by=by)
        wanted_by = LIE_DETECTOR_WANTED if by == LIE_DETECTOR_BY else by
        self.wanted_park = None if outcome.there else WantedPark(outcome.said(), urgent, now, wanted_by)
        if self.on_outcome is not None:
            self.on_outcome(self.last_outcome, by)
        self._hook("parked", self.last_outcome, by)

    # --- the game sent behind while she hunts ----------------------------------------------------------------------

    def foreground(self, front: bool | None) -> None:
        """(any thread: the agent's desktop thread, Windows' EVENT_SYSTEM_FOREGROUND) The foreground changed: the game's
        now (`front`), another window's, or one that couldn't be read (None) (`self.front`: FrontWatch); not the game's,
        when kept (`_front_left`: a return of the game after it isn't the agent's own bring-forward's)."""
        if front is None or not front:
            self._front_left = self.ports.clock.monotonic()
        self.front.told(front if front is None else bool(front))

    def _front_said(self, text: str) -> None:
        self.log(f"agent: {text}")
        telemetry.emit("event", kind="front", text=text)

    def _front_back(self) -> str | None:
        """(FrontWatch's `back`, on the telling thread: the words of a loss while she hunts) How the game sent behind
        comes back now, where it isn't by her looks' quiet rule: while her hunt's stop for a `ctl stop --quit` waits for
        it (`_quit_at`, its QUIT_WAIT_S not over; not `run --restart`'s, whose stop brings nothing back), the agent
        brings it to the front itself at once at her next look (QUIT_BACK: `_quit_hunt`, the owner's answer 3 of
        2026-11-25; a restart taken as a quit, its words, `_said_as`); None: by that rule, FrontWatch's own words."""
        at = self._quit_at
        if at is None or self._restarting or self.ports.clock.monotonic() >= at + QUIT_WAIT_S:
            return None
        return self._said_as(QUIT_BACK)

    def _front_taken(self, why: str) -> None:
        """(FrontWatch's on_taken: the telling thread, at the loss that takes the hunt over) The front held (FrontWatch:
        the gate refuses every bring-forward and every plan's focus from now, `front_refused`) until the next `ctl hunt`
        the loop takes (`_start_hunt`, `_on_hunt`); the session's stop asked (TAKEN_BY: the hunter's own gates at once,
        its hands off, no plan of her actions' played, StopAsked at her next look), unless one is already; every plan
        handed over cut (`_cut`, not with the alarm up); said. The segment ends at its hunter's next look, glance or
        failing look (FrontWatch.check) or that stop, and the session with it (`_taken_over`); counted in a hunt's
        resume's wait after a Lie Detector (FrontWatch.count), the session ends at that wait's next look at the alarm
        (`_taken_waiting`)."""
        self.front.hold(f"{TAKEN_BY} ({why})")
        session = self._hunting
        if session is not None and not session.stop.asked():
            session.stop.ask(TAKEN_BY)
        self._cut(with_alarm=False)
        self._front_said(f"{why}: someone is using the PC; the hunt ends at its next look, and {FRONT_HELD}")

    def front_refused(self, plan: bool = False, own: float | None = None) -> str | None:
        """(the agent's process's gate: window.front_refused, set by `loop`) Why nothing of the agent's process may
        bring the game to the front now, itself (window.bring_to_front: her looks' Feed.bring_forward and full frames,
        the size fix, a start's restore, a `ctl stop --quit`'s own: `_quit_front`) or, `plan`, by a plan's `focus`
        (control.client.send); None: it may. In turn: the front held after a takeover (FrontWatch.held); the hard stop
        (client.stopped); the agent's end asked, or a hard stop whose gate isn't shut yet (`stopping`: `shutdown`'s,
        which shuts no gate, in any state, IDLE and WAITING too, where no session's stop carries it: her pet's panel
        read under way as Ctrl+C came had the game brought in front of the console it was pressed in, the review of
        S1U-agent's fixes; and once a `ctl stop --quit` is answered, its end next); lab/STOP there, but for a plan's
        (STOP_THERE: a stop by hand the controller is told of only as the key player ends, tens of seconds on after a
        Lie Detector, which the review of 370c3621 found the agent's own look at its pass dialog let through, as a
        quit's, a hunt's resume's and her hunt's looks would have; the player refuses a plan asking focus with it there
        before it focuses, control.player, and one written meanwhile is the next player's); `run --restart`'s wait
        (what it waits out: nothing of the old agent's brings the game forward, RESTART_HOLDS, but its look at the pass
        dialog of a Lie Detector it waits out, `_looking`, by a quit's rule below); the running session's stop, once
        it has nothing more of the agent's own sent for its hunt (agent.session.Stop.stopping: a held stop, `tour
        --loop`'s end, `run --restart`'s, or one asked `now`; the session the loop made known as running, from before
        its build, or the one run_session drives), so a whole frame's read under way as it came (agent.session.Frames
        asks it before a read alone), a start's restore wait or a size fix's press brings nothing forward after it, at
        its switch or at any look of its wait (the review of S1U-agent: a read's bring-forward had gone after a held
        stop); a `ctl stop --quit`'s wait (the owner's answers (b) of 2026-11-24's third round and 3 of 2026-11-25: the
        agent brings the game to the front itself, never by a plan, QUIT_HOLDS; but for the window fix's tick in it,
        `_quit_fix`, its Alt+Enter going by its own gate only with the game in front already), a hunt's segment running
        (FrontWatch.armed), a hunt's start built again after the Lie Detector at its start, all through its build
        (`_again`: `_start_again`, the review of S1X-start-ld; no loss counted then), or the agent's own look at a Lie
        Detector's pass dialog, all through its bring-forward (`_looking`: a hunt's resume's, `_resume_front`, the
        review of S1Z-ld-dialog's fixes having found none held it in the session's wait, and none once a takeover is
        counted in that wait, its losses counted from its first, FrontWatch.counting; a quit's or a restart's,
        `_quit_front`'s `look`; the agent's own with none of those waiting on it, `_idle_front`): never by a plan (her
        looks bring it back), nor in a segment while her hunt stands still at the wrong resolution, the game's window
        read so (`_stood_wrong`, `_wrong_resolution`: HUNT_WRONG_HELD, nothing of the agent's own setting it right, so
        a minimized game isn't restored over the person's window for nothing; the audit of run K found it pulled
        forward 16 times in 9 minutes there, the person minimizing it again each time, the takeover's bound never
        reached), and otherwise only by `_front_quiet`'s rule (Windows telling the foreground's changes,
        where it is known, nobody at the keyboard or mouse for FRONT_QUIET_S; in a quit's wait by someone's last input
        its watch has seen, `_quiet_why`, the agent's own aside), from the segment's start: her looks' bring-back, and
        the size fix's Alt+Enter too (it presses keys in the game, in front or not); a `ctl stop --quit`'s own
        bring-forward, all through it (`_fronting`: its park's, its look at the pass dialog, her hunt's stop's; not a
        restart's look), by
        that rule but for the quiet, at once (the owner's answer 3 of 2026-11-25: "the game should be switched to the
        top immediately and execute park"; her hunt's stop's once Windows has told the game left the front since the
        agent's own last bring-forward came, its loss counted, and none once a takeover is counted); then no key player
        up (the ports' input,
        PLAYER_INFO's pid alive, and its mutex held, `_player_held`: a Lie Detector come meanwhile would raise no
        alarm), not for a plan's (the player looks for the Lie Detector before it takes one). `own`
        (window.front_refused's: the s since the asker's own last keys were played, a size fix's Alt+Enter after one it
        played, control.window_size._press): an input no newer than those keys (OWN_KEYS_SLACK_S) is theirs, not
        someone's, so the quiet rule, which let its first through, doesn't hold its way back FULL_HOLD_S on (the game
        had been left full screen by its own first's keys: the review of U4); an input past them is someone's, and
        holds it as any. The game in front is no reason of its own: bring_to_front does nothing then anyway, and the
        size fix must still be let press, once the input is quiet (its way back too, `own`). Its words carry no input
        age (a try it holds says them once)."""
        front = self.front
        if (held := front.held) is not None:
            return f"{held}: {FRONT_HELD}"
        if (stopped := client.stopped()) is not None:
            return stopped
        if (ending := self.stopping()) is not None:  # (the agent's end asked: in any state, a session running or not)
            return ending
        if not plan and _stop_there():  # (a stop the controller may not be told of yet: held all the same)
            return STOP_THERE
        wait = self._quitting
        if wait is not None and wait.restart and not self._looking:  # (`run --restart`: what it waits out, then the
            return RESTART_HOLDS                                       # agent's end; its look at the dialog aside)
        quitting = wait is not None and not wait.parking and not self._fixing  # (the window fix: its own gate)
        session = self.session if self.session is not None else self._hunting
        if session is not None and (stopping := session.stop.stopping()) is not None:
            return stopping
        # (a quit's wait, a segment, a start built again, the agent's own look at the pass dialog: one rule)
        if quitting or front.armed or self._again or self._looking:
            if plan:
                return (self._said_as(QUIT_HOLDS) if quitting else
                        "a hunt's segment runs: its looks bring the game back, not its plans" if front.armed else
                        "a hunt's start is built again after the Lie Detector: its looks bring the game back, not its "
                        "plans" if self._again else
                        "the agent brings the game to the front itself to look at the pass dialog, not by a plan")
            if front.armed and self._stood_wrong and (wrong := self._wrong_resolution()) is not None:
                return f"{wrong}: {HUNT_WRONG_HELD}"  # (her hunt stands still there: `_hunt_wrong`)
            if (why := self._front_quiet(own, quit=quitting and own is None, at_once=self._fronting)) is not None:
                return why
        if not plan and (self.ports.input.up() is not True or not self._player_held()):
            return "no key player up: a Lie Detector on screen would raise no alarm"
        return None

    def _front_quiet(self, own: float | None = None, quit: bool = False, at_once: bool = False) -> str | None:
        """(the gate's rule for her looks' bring-back in a segment and a start built again, and for a `ctl stop
        --quit`'s own: `front_refused`) Why the game may not be brought forward now, in words; None: it may. Only with
        Windows telling the foreground's changes (FrontWatch.heard), where it is known (`front` not None), and nobody
        at the keyboard or mouse for FRONT_QUIET_S (the desktop's `input_age`, anyone's; not known: someone is), an
        input no newer than the asker's own keys (`own`, the s since, OWN_KEYS_SLACK_S) theirs; `quit` (a quit's or a
        restart's wait: `_quiet_why`, a restart's look at the pass dialog among it), by someone's last input its watch
        has seen, the agent's own Alt+Enter and Lie Detector clicks aside; `at_once` (a quit's own bring-forward,
        `_fronting`: the owner's answer 3 of 2026-11-25), with no quiet rule, but while a segment runs (FrontWatch
        armed: her hunt's stop's, `_quit_hunt`) only once Windows has told the game left the front since the agent's own
        last bring-forward came (FrontWatch's `front` not in front, which that bring-forward set in front, FrontWatch
        .came: UNTOLD_LEFT till then), as its word alone counts that loss of her hunt's, the takeover's among them, and
        may come after her look has read the game behind (the desktop thread's queue: the review of S1J-quit-now found
        the game brought forward over the person who had just taken the hunt over, that third loss never counted, she
        parked and the quit answered parked; the review of S1J-restart-park, the same with Windows' word of the
        agent's own last return still to come, its word from before it standing). Nothing at all while a segment runs,
        or in a hunt's resume's wait where its losses count (FrontWatch.counting: its look at the pass dialog,
        `_resume_front`), once its takeover is counted (FrontWatch.word: its loss and its word taken in one hold of its
        lock, the hold of the front, `_front_taken`, set only after it: the review of S1J-restart-park found a
        bring-forward let through in between)."""
        front = self.front
        if not front.heard:
            return "Windows tells nothing of the foreground's changes: the game isn't brought back"
        where, taken = front.word()
        if (front.armed or front.counting) and taken is not None:  # (counted, the front not held yet: `_front_taken`'s,
            return f"{TAKEN_BY} ({taken}): {FRONT_HELD}"             # after its word)
        if where is None:
            return "where the foreground is isn't known: the game isn't brought back"
        if at_once:  # (a segment's: only on a departure Windows has told since the agent's own last bring-forward)
            return UNTOLD_LEFT if front.armed and where else None
        why = self._quiet_why() if quit else None
        age = None if quit else self._input_age()
        if why == UNTOLD or (not quit and age is None):
            return "whether the keyboard or mouse is in use can't be told: nothing is brought forward"
        if why == IN_USE or (not quit and age < FRONT_QUIET_S and (own is None or age < own - OWN_KEYS_SLACK_S)):
            return f"{IN_USE}: nothing is brought forward till {FRONT_QUIET_S:g} s after its last use"
        return None

    def front_held(self) -> str | None:
        """The front held after a takeover, its words (FrontWatch.held), till the next `ctl hunt`; None: it isn't."""
        return self.front.held

    def own_return(self, back: float) -> bool:
        """(the window fix's gate, agent.care.FixGate.why_not: its hold of twice guard.BACK_S after the game's return,
        whoever brought it maybe about to play her) Whether the game's return to the front `back` s ago, as the guard's
        looks at her input saw it, was a `ctl stop --quit`'s own bring-forward (`_own_front_at`: its park's, its look at
        the pass dialog, her hunt's stop's, each taken for the agent's own, the game seen out of the front as it began
        and nobody's input in it, `_quit_front`; not `run --restart`'s look, nor a hunt's resume's, nor the agent's own
        with none of those waiting on it, `_idle_front`, which go by the quiet rule), so nobody brought it there to hold
        for: that look within OWN_RETURN_S of it, Windows telling no foreground but the game's since (`_front_left`),
        and no input of anyone's since (the desktop's input age, none past OWN_KEYS_SLACK_S before it: Windows tells
        its last input in GetTickCount's steps, so one just after it may read as a step before it, and the slack leans
        toward someone, as `_someone_since`'s does; the review of S1J-quit-now found an input up to OWN_KEYS_SLACK_S
        past it let through, and the review of f839fead one a step after it read before it; not told: not known,
        held). The gate holds such a return
        guard.BACK_S all the same, its looks blind to input that soon after
        a return (the review of S1J-quit-now found a touch then, in a try begun at once, taken for its Alt+Enter's and
        her park begun at once over it): from then on they see every touch, through its try too. The owner's answer 3
        of 2026-11-25 has the quit bring the game forward at once, and the hold counted from it had left no room within
        the quit's QUIT_WAIT_S for her park after a client of the wrong size set right (run G's minor 3)."""
        at = self._own_front_at
        if at == float("-inf") or self._front_left > at:
            return False
        now = self.ports.clock.monotonic()
        if not at - OWN_KEYS_SLACK_S <= now - back <= at + OWN_RETURN_S:
            return False
        age = self._input_age()
        return age is not None and now - age <= at - OWN_KEYS_SLACK_S

    def _quiet_why(self) -> str | None:
        """(a `ctl stop --quit`'s or `run --restart`'s wait: its park with the game in front, `_quit_quiet`, and the
        gate on a restart's look at the pass dialog, `_front_quiet`; a quit's own bring-forward goes at once, the
        owner's answer 3 of 2026-11-25) Why it waits for the keyboard or mouse, in words: IN_USE, someone
        has used either within FRONT_QUIET_S, by someone's last input its watch has seen (`_Quiet`: Windows' last
        input sampled at every tick, and every QUIET_LOOK_S while one of the agent's own Lie Detector clicks may be
        played, `_nap`, the window fix's own Alt+Enter and the agent's own Lie Detector clicks aside, the owner's option
        B of 2026-11-24's second round), or UNTOLD, the desktop's input age not told (someone counts as
        at it: fail closed); None: nobody has. With no watch (none taken), Windows' last input as it is."""
        age = self._input_age()
        if age is None:
            return UNTOLD
        quiet = self._quiet
        if quiet is None:
            return IN_USE if age < FRONT_QUIET_S else None
        now = self.ports.clock.monotonic()
        quiet.observe(now, self.ports.clock.time(), age, self._lie_clicks)
        last = quiet.last()
        return IN_USE if last is not None and now - last < FRONT_QUIET_S else None

    def _watch_input(self, tell: bool = True) -> None:
        """(each tick, and each look of a hunt's wait on the Lie Detector: `_drain`; and between them every QUIET_LOOK_S
        while one of the agent's own Lie Detector clicks may be played, `tell` False: `_nap`) A `ctl stop --quit`'s or
        `run --restart`'s watch on the keyboard and mouse (`_Quiet`) told Windows' last input now, while one is taken;
        none told, the input age not told."""
        quiet = self._quiet
        if quiet is None or self._quit_at is None:
            return
        age = self._input_age()
        if age is not None:
            quiet.observe(self.ports.clock.monotonic(), self.ports.clock.time(), age, self._lie_clicks, tell=tell)

    def _clicking(self) -> bool:
        """(`_nap`) Whether one of the agent's own Lie Detector clicks may be played now with a `ctl stop --quit`'s or
        `run --restart`'s watch on the keyboard and mouse taken (`_quiet`, `_quit_at`): the agent halted on a Lie
        Detector, its alarm up or its clear's settle or pass dialog's wait under way, its own or a hunt's wait's (the
        Violetta watcher's OK click lands in that dialog's wait: control.violetta_live)."""
        return (self._quiet is not None and self._quit_at is not None and self.state is State.HALTED
                and self.halt is Halt.LIE_DETECTOR)

    def _nap(self, seconds: float) -> None:
        """(the loop's wait between its ticks, a hunt's wait on the Lie Detector's between its looks at the alarm)
        `seconds` on the ports' clock; while one of the agent's own Lie Detector clicks may be played with a quit's or
        a restart's watch on (`_clicking`), Windows' last input looked at every QUIET_LOOK_S meanwhile (`_watch_input`,
        kept, told at the next tick's look), so a touch right after a click's pointer's trail, or right after its
        release, is seen apart from it (`_Quiet`: TRAIL_GAP_S; the audit of run J found the looks every TICK_S alone
        leaving one within a quarter of a second of either taken for the click, her park after the Lie Detector at
        once over it)."""
        clock = self.ports.clock
        if not self._clicking():
            return clock.sleep(seconds)
        end = clock.monotonic() + seconds
        for _ in range(int(seconds / QUIET_LOOK_S) + 1):  # (bounded: a clock whose sleep moves nothing ends it too)
            left = end - clock.monotonic()
            if left <= 0:
                return
            clock.sleep(min(QUIET_LOOK_S, left))
            self._watch_input(tell=False)

    def _lie_clicks(self) -> list[tuple[float, float | None]]:
        """When the key player played each of the agent's own Lie Detector clicks its log's tail has (the ports' input
        `lie_clicks`: the Violetta watcher's pass's OK, an answer's, a move on the board; each line's whole-second
        stamp dated, and when that line was written where that's known, the log's last: wall times; None, not known);
        none known (no such port, it raises): []. An entry with no stamp is left out, a write time that isn't one not
        known."""
        clicks = getattr(getattr(self.ports, "input", None), "lie_clicks", None)
        try:
            got = [] if clicks is None else list(clicks())
        except Exception:
            return []

        def number(t) -> bool:
            return isinstance(t, (int, float)) and not isinstance(t, bool)
        out = []
        for click in got:
            stamp, written = click if isinstance(click, tuple) and len(click) == 2 else (None, None)
            if number(stamp):
                out.append((stamp, written if number(written) else None))
        return out

    def _dialog(self) -> tuple[bool | None, float | None, float | None]:
        """The Lie Detector's pass dialog as the perception service's looks last had it (the ports' `dialog.look()`:
        True seen, False not seen, None not known, the game behind or minimized among it; since when; when that last
        look was: the ports' monotonic); ports without it (the simulator's) have none: not seen, ever, every look
        newer than anything. One that raises, or says what isn't one of those: not known."""
        port = getattr(self.ports, "dialog", None)
        if port is None:
            return False, float("-inf"), float("inf")
        try:
            got = tuple(port.look())
            seen, since = got[0], got[1]
            at = got[2] if len(got) > 2 else since
        except Exception:
            return None, None, None
        if not isinstance(seen, bool):
            return None, None, None

        def number(t):
            return t if isinstance(t, (int, float)) and not isinstance(t, bool) else None
        return seen, number(since), number(at)

    def _fresh(self, at: float | None) -> bool:
        """Whether a look of the pass dialog's at `at` came after the agent last brought the game to the front itself
        (`_fronted_at`: none before it says anything of the game in front since)."""
        return at is not None and at > self._fronted_at

    def _dialog_gone(self, seen: bool | None, since: float | None, at: float | None) -> bool:
        """Whether the pass dialog is seen gone (the look `seen`, `since`, `at`): not seen on every look for
        DIALOG_GONE_S, counted from the agent's own last bring-forward at the soonest, a look since among them."""
        return (seen is False and since is not None and self._fresh(at)
                and self.ports.clock.monotonic() - max(since, self._fronted_at) >= DIALOG_GONE_S)

    def _dialog_now(self) -> tuple[bool | None, float | None, float | None]:
        """The pass dialog's look now (`_dialog`), kept in mind: seen up, so till it's seen gone (`_dialog_was_up`:
        `_dialog_gone`; or no game window, a closed game having none), and when it last was (`_dialog_up_at`); a look
        that has it not up, made after the Lie Detector's alarm was last read up and after a key player was last read
        down or held, so since the agent's start too (`_dialog_sure`: none comes up without a Lie Detector)."""
        seen, since, at = self._dialog()
        if seen is True:
            self._dialog_was_up = True
            self._dialog_up_at = self.ports.clock.monotonic() if at is None else at
        elif self._dialog_was_up and (self._dialog_gone(seen, since, at) or self._no_game()):
            self._dialog_was_up = False
        if seen is False and at is not None and at > self._alarm_seen_at:
            self._dialog_sure = True
        return seen, since, at

    def _alarm_read(self, info: dict | None) -> None:
        """The Lie Detector's alarm as just read (the loop's tick, a hunt's wait on it: `info`): up, its pass dialog
        may be up after it, not known till a look has it not up since (`dialog_unsure`); up after a read that had it
        down (a new cycle's first), the last sighting of a dialog dropped (`_dialog_up_at`: an earlier cycle's)."""
        if info is not None:
            if not self._alarm_was_up:
                self._dialog_up_at = None
            self._dialog_sure, self._alarm_seen_at = False, self.ports.clock.monotonic()
        self._alarm_was_up = info is not None

    def _player_read(self) -> None:
        """(each tick, after the alarm's read) No key player up (the ports' input, not True or raising; or its mutex
        not held: `_player_held`), or one held by a hard stop (asked, or HALTED(STOPPED) till `ctl resume`): a Lie
        Detector come then raises no alarm (the key player's watchdog raises it; the perception service records it for
        its clips alone: control.recording), so its pass dialog may be up after it, not known till a look has it not
        up since, as after an alarm read up (`dialog_unsure`). The review of cf1c4bfc found her pet tended, the game
        brought forward for its plan, into a dialog a Lie Detector left up in a hard stop, `ctl resume` typed in a
        console."""
        try:
            up = self.ports.input.up() is True
        except Exception:
            up = False
        held = self._hard is not None or (self.state is State.HALTED and self.halt is Halt.STOPPED)
        if held or not up or not self._player_held():
            self._dialog_sure, self._alarm_seen_at = False, self.ports.clock.monotonic()

    def dialog_unsure(self) -> str | None:
        """(her pet's tend, agent.care.PetFeature, after `pass_dialog_up`) Why her pet's keys wait on the Lie Detector's
        pass dialog not known (DIALOG_UNSURE): no look has had it not up since the agent's start, since the Lie
        Detector's alarm was last read up, or since a key player was last read down or held by a hard stop (a Lie
        Detector raises no alarm then: `_player_read`; `_dialog_sure`, `_dialog_now`), so it may be up (left by the
        agent before this one, or come with a Lie Detector in a halt whose clear the agent doesn't follow through its
        dialog: an error's, a hard stop's, its alarm cleared by `clear-alarm`), and a tend's keys (a food's, a fullness
        read's double-click and Esc) would go into it, the tend bringing the game forward for its plan (at another size
        than 1366x768 the dialog is never looked at, till the client is set to it); None: one has (seen up
        is `pass_dialog_up`'s). The review of S1Z-ld-dialog found a tend made at a start with the dialog left up behind
        the game, and after an error's halt a Lie Detector came and went in; the review of cf1c4bfc, one after a hard
        stop's, a Lie Detector come in it with no key player up to raise its alarm."""
        self._dialog_now()
        return None if self._dialog_sure else DIALOG_UNSURE

    def pass_dialog_up(self) -> str | None:
        """(at any time) Why no move of hers starts now for the Lie Detector's pass dialog: seen up by the perception
        service's last look, or seen up and not seen gone since (`_dialog_now`: the look not known since, the game sent
        behind, say: the review of S1Z-ld-dialog found a hunt asked to wait for its close started then, its looks
        bringing the game forward and her keys going to the dialog), DIALOG_LEFT; None: neither (not known holds
        nothing more here: where the agent brings the game forward itself, its moves wait for a look since,
        `_dialog_after_front`; after a Lie Detector it waits on it itself, `_dialog_holds`). The agent's WAITING on it
        (`_why_waiting`), a hunt's start (`_start_hunt`) and its looks (`_dialog_check`), the guard's park
        (agent.care.GuardFeature) and her pet's food (agent.care.PetFeature) ask it; retreat_to_safety looks itself
        (behavior.retreat._blocked, and before each plan)."""
        seen = self._dialog_now()[0]
        return DIALOG_LEFT if seen is True or self._dialog_was_up else None

    def park_unseen(self) -> str | None:
        """(every park of hers: the guard's, agent.care.GuardFeature, after `pass_dialog_up`; a `ctl stop --quit`'s,
        `_park_held`; a `ctl park`'s and a `ctl stop`'s from IDLE or an error's halt, `_on_park`, `_on_stop`; one asked,
        `_park_asked`) Why it waits on a Lie Detector's pass dialog not seen gone as the agent before ended
        (KEPT_UNSEEN, with the client's size where no look can come: `_kept_size`): at a quit's or a restart's bound,
        parked or not, or halted on that Lie Detector's cycle, its own or a hunt's wait's (`_park_unseen`, from the
        crash marker's `dialog`, apart from any park: marker.unseen, `_start`, on the game's same process whatever the
        map), or, in this agent's run, a hunt taken over in its wait to resume with it not seen gone (`_taken_waiting`:
        TAKEN_UNSEEN, `_unseen_words`), till a look since this agent's start, and since
        that Lie Detector's alarm, has it not up (`dialog_unsure`: one made with the game in front at its own 1366x768
        alone), as a quit's park waits for one after its own bring-forward (`_dialog_after_front`), then never again for
        it (dropped, said); whatever park is wanted meanwhile, or none
        (the dialog's, not that park's: the review of 994b93f8 found it dropped with the park it was kept on, by a `ctl
        park`'s outcome, the guard's note done for someone playing her or another park wanted, and the guard's parks
        made into the dialog after it). None: no such dialog, or a look has. The audit of S1J found that park made at
        the next start blind to the dialog, its look not known (another client size), keys into a dialog maybe up; the
        review of 994b93f8, a quit's, a `ctl park`'s and a `ctl stop`'s made so, the guard's alone held."""
        if not self._park_unseen:
            return None
        if self.dialog_unsure() is None:
            self._park_unseen, self._unseen_words = False, KEPT_UNSEEN
            self.log("agent: a look has had the Lie Detector's pass dialog not up since the agent's start: her parks "
                     "aren't held for it any more")
            return None
        size, words = self._kept_size(), self._unseen_words
        return words if size is None else f"{words}: {size}"

    def _dialog_after_front(self) -> str | None:
        """(a `ctl stop --quit`'s park: `_quit_tick`) Why her move waits on the pass dialog once the agent has brought
        the game to the front itself (`_fronted_at`: a quit's, a look at the dialog after a Lie Detector), till a look
        since has it not up (`_front_clear`, once): seen up (DIALOG_LEFT: WAITING on it next), or no look since, not
        known counting as up (DIALOG_UNKNOWN); None: one has, or no bring-forward of the agent's own. The review of
        S1Z-ld-dialog found her park begun at the tick after the bring-forward, on a look from before it (not known with
        the game behind), the dialog up."""
        if self._front_clear:
            return None
        seen, _, at = self._dialog_now()
        if seen is False and self._fresh(at):
            self._front_clear = True
            return None
        return DIALOG_LEFT if seen is True else DIALOG_UNKNOWN

    def _park_held(self, size: str | None) -> str | None:
        """(a `ctl stop --quit`'s park in its own wait: `_quit_tick`'s, by `_quit_front`'s reads) What holds her park on
        the Lie Detector's pass dialog, in words: a park of hers held for that dialog not seen gone as the agent before
        ended (`park_unseen`, with the client's size where no look can come), or the game brought to the front by
        the agent itself with no look since that has the dialog not up (`_dialog_after_front`: seen up, DIALOG_LEFT;
        not known, DIALOG_UNKNOWN; at a client size the dialog isn't looked at and the window fix won't set right,
        `size`, FRONT_UNSEEN, as no look comes there: the review of 994b93f8 found the dialog's words said of a
        minimized game the agent had restored there, in a run with no Lie Detector); None: neither."""
        unseen = self.park_unseen()
        if unseen is not None:
            return unseen
        why = self._dialog_after_front()
        return FRONT_UNSEEN.format(size=size) if why == DIALOG_UNKNOWN and size is not None else why

    def _dialog_check(self, *_) -> None:
        """(a hunt's looks and glances from its start's on, the agent's own: `_start_hunt`, `_segment`) PassDialogUp
        once the pass dialog is seen up, while she hunts (HUNTING, a session running; nothing in her retreats' and
        parks', which have their own check): by the look's or glance's own frame first (its Scene's or its state's
        `pass_dialog`, the perception service's look on that very frame: localization.worldstate.to_scene carries it
        onto a look's), then by the agent's own client (`pass_dialog_up`, seen up and not seen gone since). A hunt
        started on a look that wasn't known, the game behind, its looks bringing the game forward, ends at the first
        that has it up, before anything is sent into it (the review of S1Z-ld-dialog; and of its fixes: the first fit
        state after her own bring-forward has it, the service looking at once on that frame, while the agent's client,
        fed on another of the service's threads, may still hold the look before, not known, so a look's Scene went
        unchecked and its plan into the dialog)."""
        if self.state is not State.HUNTING or self.session is None:
            return
        seen = getattr(_[0], "pass_dialog", None) if _ else None  # (the look's or glance's own frame's)
        if seen is True or self.pass_dialog_up() is not None:
            raise PassDialogUp(DIALOG_LEFT)

    def _out_of_view(self) -> bool:
        """Whether the game window is there but minimized or behind another window (the ports'), its frames unfit, so
        the pass dialog's look can't be known till it's brought to the front; not where that can't be told."""
        w = self.ports.window
        try:
            return w.present() is True and (w.minimized() is True or w.in_front() is False)
        except Exception:
            return False

    def _in_view(self) -> bool:
        """Whether the game window is there, not minimized and in front (the ports'): its frames unfit to look at the
        pass dialog on then for their size alone; not where that can't be told."""
        w = self.ports.window
        try:
            return w.present() is True and w.minimized() is False and w.in_front() is True
        except Exception:
            return False

    def dialog_unseen(self) -> str | None:
        """(agent.care.WindowFeature: its tick between hunts, and in this wait through `_quit_fix`) Why a client of the
        wrong size holds up more than her idle build, in words (DIALOG_SIZE): the agent waits on the Lie Detector's
        pass dialog, HALTED on a Lie Detector's clear (its own, `_cleared`, or a session's resume, `_halted`: its look
        not known, DIALOG_UNKNOWN) or WAITING on it seen up (DIALOG_LEFT), its look not known now with the game in front
        and not minimized: the perception service looks for it at the game's own 1366x768 alone, so at another size
        (full screen, say) the wait never ends by itself, and the window fix sets the client right by its own gate (the
        owner's decision of 2026-11-19; the audit of ded92acf found the agent halted for good, no guard's pass, no park
        after the Lie Detector and a hunt never resumed, the client full screen). None otherwise."""
        waits = ((self.state is State.WAITING and self.why == DIALOG_LEFT)
                 or (self.state is State.HALTED and self.halt is Halt.LIE_DETECTOR
                     and DIALOG_UNKNOWN in (self.why or "")))
        if not waits or self._dialog()[0] is not None or not self._in_view():
            return None
        return DIALOG_SIZE

    def _dialog_not_gone(self) -> str | None:
        """Why the Lie Detector's pass dialog isn't seen gone now, in words (None: it is, `_dialog_gone`): seen up, or
        not seen for under DIALOG_GONE_S (looks in a row, then a short settle), both DIALOG_UP; or not known
        (DIALOG_UNKNOWN: no look at the game's own size lately, the game behind or minimized, at another size, the
        perception service not reached or its look failing; or none since the agent last brought the game to the front
        itself); with no game window, none (a game closed has no dialog, and one started again has her at login)."""
        seen, since, at = self._dialog_now()
        if self._dialog_gone(seen, since, at):
            return None
        if seen is True or (seen is False and self._fresh(at)):
            return DIALOG_UP
        return None if self._no_game() else DIALOG_UNKNOWN

    def _dialog_closing(self) -> bool:
        """Whether the Lie Detector's pass dialog has just been seen gone, not for DIALOG_GONE_S yet (its looks in a row
        and settle under way: `_dialog_not_gone` says DIALOG_UP all the same): neither paged nor ending a quit at its
        bound then, its close being over within that settle."""
        seen, _, at = self._dialog()
        return seen is False and self._fresh(at)

    def _dialog_holds(self, cleared_at: float, idle: bool = False) -> str | None:
        """(a Lie Detector's clear's settle over: `_cleared`, a session's resume `_halted`) Why the Lie Detector isn't
        over for her moves yet, in words (`_dialog_not_gone`; DIALOG_LEFT for DIALOG_UP once PASS_DIALOG_S from the
        clear, `cleared_at`, are over: the Violetta watcher's last look at it is, so nothing of the agent's clicks it
        then); None: it is, its pass dialog seen gone. Still not seen gone then, paged once a clear (`_dialog_paged`:
        DIALOG_PAGE, or DIALOG_PAGE_UNKNOWN, `idle` DIALOG_PAGE_IDLE: the agent's own wait with nothing else waiting on
        it, whose own look brings the game forward, `_idle_front`; its tries all made by then, DIALOG_PAGE_TRIED, true
        whatever the game's view, their end paged so, none after it, `_idle_tried`: the review of a4df5fc1 found
        DIALOG_PAGE_IDLE paged with none left, the game in front; or, where that look can't come in this halt,
        `dialog_page_yours` with why, `_idle_never`; [alerts] guard, not critical), the wait going on with nothing sent;
        not while it's just been seen gone (`_dialog_closing`: its settle, over in DIALOG_GONE_S)."""
        why = self._dialog_not_gone()
        if why is None:
            return None
        if self.ports.clock.monotonic() - cleared_at < PASS_DIALOG_S or self._dialog_closing():
            return why
        if self._dialog_paged != cleared_at:
            self._dialog_paged = cleared_at
            if why == DIALOG_UP or not idle:
                text = DIALOG_PAGE if why == DIALOG_UP else DIALOG_PAGE_UNKNOWN
            elif self._idle_tried():  # (their end paged with it: none as the game goes behind again, `_idle_front`)
                text = DIALOG_PAGE_TRIED
                self._idle_look = (*self._idle_look[:3], True)
            else:
                never = self._idle_never()
                text = DIALOG_PAGE_IDLE if never is None else dialog_page_yours(never)
            self._page(DIALOG_TITLE, text, False, "guard")
        return DIALOG_LEFT if why == DIALOG_UP else why

    def _dialog_words(self, cleared_at: float) -> str | None:
        """Why a Lie Detector cleared at `cleared_at` isn't over for her moves now, in words, as `_dialog_holds` says
        it, nothing paged (a reply's words: `_said_wait_stopped`; a cycle the agent takes over, `_own_cycle`); None: its
        pass dialog seen gone."""
        why = self._dialog_not_gone()
        if (why != DIALOG_UP or self.ports.clock.monotonic() - cleared_at < PASS_DIALOG_S
                or self._dialog_closing()):
            return why
        return DIALOG_LEFT

    def _input_age(self) -> float | None:
        """S since the last keyboard or mouse input, anyone's (the ports' desktop: window.last_input_age); None if it
        can't be told (no desktop port, it raises, or it isn't a number)."""
        age = getattr(getattr(self.ports, "desktop", None), "input_age", None)
        try:
            got = None if age is None else age()
        except Exception:
            return None
        return got if isinstance(got, (int, float)) and not isinstance(got, bool) else None

    @staticmethod
    def _player_held() -> bool:
        """Whether the key player holds its mutex (control.player.running, as the Keeper asks it): Windows lets it go
        however the player ended, where PLAYER_INFO is left behind by a killed player with a pid Windows may give again
        (the ports' `up` alone passed then). Raising: False."""
        try:
            from ..control import player
            return player.running() is True
        except Exception:
            return False

    # --- a hunt session -----------------------------------------------------------------------------------------

    def run_session(self, session: HuntSession, between: Callable[[], None] | None = None,
                    started: Callable[[], None] | None = None, on_build: Callable | None = None,
                    alarmed: Callable[[], None] | None = None) -> Over:
        """Drive `session` from its start to its end (see the top), on this thread: its stack built (`start`), a gc
        freeze then (its own, gcstats.freeze: unless `session.freeze` is off, the simulator's), its hunter stoppable
        (by the session's Stop), then its segments; after an answered Lie Detector its stack built afresh first, on its
        perception client and eyes, nothing sent (`_resume`). Each segment's end goes through the one end handler,
        `_after`, its retreat or park ended at her next look by the session's `cancel` once it's set:
        - its time up (with the Lie Detector's alarm down: up, it's the Lie Detector's end) ends it (Over.TIME_UP) and
          she parks (PARK, the segment's parks_at_end: as `tour --loop` parked at its time up);
        - a stop: the end handler's lines, page and retreat, then it's over (Over.SAFETY_STOP for the safety stop,
          never resumed: decision 4; Over.STOPPED for a stop asked for; Over.STOP for the rest);
        - the Lie Detector: her retreat within her window, then the wait (`_halted`, `between()` called at every look
          at the alarm: what goes on while she's halted, nothing that sends input but the window fix's Alt+Enter twice
          in its resume's wait on the pass dialog, its look not known with the game in front at another client size,
          by the fix's own gate: `_quit_fix`), which ends it or resumes it.
        Two don't: anything else a segment raises (Failed) ends it (Over.GAME_GONE for the game gone, with no park
        wanted, else Over.ERROR) and is raised again, untouched, as run_once lets it go, unless the Lie Detector's
        alarm is up (then it's the Lie Detector's end, the failure said; the game gone aside: no retreat could go, and
        a resume would act on a game relaunched meanwhile); and a hard stop (the session's Stop asked `now`) ends it
        (Over.STOPPED) whatever ended its segment, the alarm too, with no retreat, no park and no wait, and no park
        wanted after it, whatever her retreat or park in it left (none for the guard to make); asked before a segment
        starts (while its stack is built, say, or built afresh at a resume), none starts, nor is it told started, and
        asked before its stack is built (or with the session over already), none is (its start sends keys live:
        agent.build.hunter_for's), nor built afresh before a resume (none is then: `_resume`); asked while it's built,
        its start is cut short at its next plan (refused: the hard stop's gate, control.client.stop_all), Over.STOPPED
        as well, said, not raised. A held stop (its Stop asked with no park: `tour --loop`'s end) is the same at its
        start (agent.session.Stop.stopping: the review of S1T-agent found her stack built all the same, its size fix, a
        minimized game brought back, her chat box's and stat window's keys and clicks sent after it, and the hunt told
        it hunts): asked before its build, none; asked as it's built, its start cut short at its next step, plan or
        look (the build's `stopped`, agent.build.hunter_for), said, not raised; nor told it hunts; none built afresh at
        a resume once it's asked; and none of its segments starts after it (`_held_before`: Over.STOPPED, nothing of
        the agent's own sent, a park wanted, the guard's, as its end in a segment has it). The Lie Detector's alarm that
        stops its start (raised out of it: her HP's wait, her chat box's check, her stat window's read, `_fit_start`'s
        size fix) is one during the hunt, not a failed start (the owner's answer 3 of 2026-11-22): `alarmed()` told, her
        retreat where one can be made, then the wait on it, and at a clear a resume would take, its start built again
        from scratch (`_start_alarmed`, HuntSession.start_again: as often as one stops it), held all through to a
        resumed segment's gate on bringing the game forward (`_start_again`), a hard or a held stop asked by then as
        above. What else fails its start is raised (Over.BUILD_FAILED), as is what fails a resume's build or
        its start's again (Over.BUILD_FAILED too), and so is anything that escapes it later, the session over then if it
        isn't yet (Over.ERROR: one reason, once), said with the part it failed in. Its pages are flushed (FLUSH_S at
        most) before it returns why it's over. `started()`: told once its stack is built (at its start, or again after
        a Lie Detector at its start), before its first segment (the agent's reply to `ctl hunt`); `alarmed()`: told as
        the Lie Detector's alarm stops its start, before her retreat (the agent's reply to `ctl hunt` then: it starts
        once that's answered); `on_build(hunter)`: told of each stack built, the start's (before `started`) and each
        resume's, before its next segment. The game sent behind its policy's focus_losses times within
        focus_loss_window_s while a segment runs ends it, taken over (Over.TAKEN_OVER: `_taken_over`; the agent's
        FrontWatch, its numbers the session's from its start, the session whose stop a takeover asks while it runs:
        `_hunting`), those of a resume's wait after a Lie Detector counted too, from the agent's own bring-forward to
        look at its pass dialog on (`_halted`, `_taken_waiting`)."""
        say = session.log
        self._on_build = on_build
        self._handed = None
        self.front.start(session.policy.focus_losses, session.policy.focus_loss_window_s)
        built, stopped_by = False, None
        if session.over is None and session.stop.stopping() is None:  # (a hard or a held stop asked before its build:
            built, stopped_by = self._build_start(session, session.start)  # none, nothing of it sent; over as below)
        policy = session.policy
        say(f"session: map {policy.map_id}, "
            + ("until stopped" if policy.minutes is None else f"{policy.minutes:g} minutes, the time halted counted")
            + f"; resumed after an answered Lie Detector: {'yes' if policy.resume else 'no'}")
        self._part = "its start's word"
        self._hunting = session  # (whose stop a takeover asks: `_front_taken`)
        try:
            while stopped_by is not None:  # (the Lie Detector's alarm stopped its start: as one during the hunt)
                again, stopped_by = self._start_alarmed(session, stopped_by, between, alarmed), None
                if again and session.stop.stopping() is None:  # (none once a hard or a held stop is asked: as below)
                    self._part = "its start again after the Lie Detector"
                    say("session: its start built again from scratch after the Lie Detector at its start (the "
                        "owner's answer 3 of 2026-11-22): nothing perceived before it kept")
                    built, stopped_by = self._start_again(session)
            if built and session.stop.stopping() is None:  # (a hard or a held stop asked as its stack was built: not
                if on_build is not None:                   # told it hunts)
                    on_build(session.hunter)
                if started is not None:
                    started()
                self._part = "its gc freeze"
                self._freeze(session)
                session.hunter.stoppable = True  # (the session's Stop: Hunter.stop_asked)
            while session.over is None:
                if session.stop.now:  # (before each segment: none starts once a hard stop is asked)
                    self._stopped_before(session)
                elif session.stop.stopping() is not None:  # (nor once a held stop is)
                    self._held_before(session)
                elif self._segment(session, between):  # (to resume: its stack built afresh first, the segment let go)
                    self._resume(session)
        except BaseException as e:  # (a segment's failure is over and said already: its own reason kept)
            over = session.end(Over.ERROR)
            if self._part:
                say(f"session: {'over on ' if over else ''}an error in {self._part} ({type(e).__name__}: {e})")
            raise
        finally:
            self._hunting = None
            self.ports.notifier.flush(FLUSH_S)
        if session.stop.now:  # (a hard stop: no park wanted after it, none of its retreat's or park's: question 73)
            self.wanted_park = None
        say(f"session over: {session.over.value} ({len(session.segments)} segment(s), {session.resumes} resume(s))")
        return session.over

    def _build_start(self, session: HuntSession, build: Callable[[], None]) \
            -> tuple[bool, client.LieDetectorAlarm | None]:
        """(run_session) Its start's build (`build`: HuntSession.start, or start_again once a Lie Detector that stopped
        it is answered): (built, the Lie Detector's alarm that stopped it with no hard or held stop asked: one during
        the hunt, `_start_alarmed`). A hard or a held stop asked as it's built (agent.session.Stop.stopping) cuts it
        short at its next step, plan or look, the alarm up or not: said, not raised, over then (a hard stop's:
        Over.STOPPED) or next (a held stop's: `_held_before`); anything else it raises ends the session
        (Over.BUILD_FAILED) and goes on raised. The hunter its start handed over with the Lie Detector's alarm (its
        `at_start`: agent.build.AtStart, its perception client open for her retreat) is let go of here on every way but
        that alarm's to `_start_alarmed` (`_let_go`: its client closed, nothing else holding it): a hard or a held stop
        asked by then (her start's look reads the alarm before the stop: Hunter.look) had it dropped with its client
        open, an acting "tour" client for the agent's whole life, its map held at the perception service (the review of
        S1X-start-ld)."""
        try:
            build()
            return True, None
        except BaseException as e:
            if session.stop.stopping() is None and isinstance(e, client.LieDetectorAlarm):
                return False, e
            self._let_go(getattr(getattr(e, "at_start", None), "hunter", None))  # (none: nothing to let go of)
            if session.stop.stopping() is None or not isinstance(e, Exception):
                session.end(Over.BUILD_FAILED)
                raise
            if session.stop.now:  # (the hard stop's gate refused its start's next plan, or it failed after it)
                session.end(Over.STOPPED)
                session.log(f"session: its start cut short by a hard stop ({session.stop.by}: {type(e).__name__}: "
                            f"{e}): nothing more sent")
            else:  # (a held stop: its start's next step, plan or look refused; over below, `_held_before`)
                session.log(f"session: its start cut short, {session.stop.stopping()} ({type(e).__name__}: {e})")
            return False, None

    def _start_again(self, session: HuntSession) -> tuple[bool, client.LieDetectorAlarm | None]:
        """(run_session, `_halted` having gone to HUNTING at a clear a resume would take after a Lie Detector that
        stopped its start) Its start built again from scratch (HuntSession.start_again, through `_build_start`), held
        all through to the gate a resumed segment's looks have (`front_refused`, `_again`): nothing of it brings the
        game forward (a minimized game's restore, her looks' bring-forward, a whole frame's read, the size fix's
        Alt+Enter: it presses keys in the game, in front or not) until nobody has used the keyboard or mouse for
        FRONT_QUIET_S, where Windows tells the foreground and it's known, and no plan of it asks for focus (her looks
        bring the game back, not her plans); FrontWatch counts no loss meanwhile (it isn't armed). The review of
        S1X-start-ld found its new perception client's wait, `_fit_start`'s size fix (Alt+Enter twice at once, its tries
        its own), her chat box's and stat window's looks, frames and plans let through with someone at the keyboard or
        mouse, where the same input holds a resumed segment's back (the owner's answer 2 of 2026-11-19)."""
        self._again = True
        try:
            return self._build_start(session, session.start_again)
        finally:
            self._again = False

    def _start_alarmed(self, session: HuntSession, alarmed: client.LieDetectorAlarm,
                       between: Callable[[], None] | None, told: Callable[[], None] | None) -> bool:
        """(run_session) The Lie Detector's alarm come as the session's start was built (`alarmed`, raised out of it:
        her HP's wait, her chat box's check, her stat window's read, `_fit_start`'s size fix), handled as one during
        the hunt, not as a failed start (the owner's answer 3 of 2026-11-22, the audit of S1 having found it
        Over.BUILD_FAILED: no retreat, no resume, `ctl hunt --wait`'s exit 1): counted (`lie_detectors`), said, the hunt
        told (`told()`: the agent's reply, it starts once that's answered), then her retreat from it within what's
        left of her window, driven by the hunter her start's steps drove her with (handed over with the alarm, its
        `at_start`: agent.build.AtStart; its perception client closed after it, `_let_go`, nothing else holding it), or,
        with none of her start's made yet (the alarm at her start's first look, before her eyes: `_fit_start`'s before
        it found the client at a size they aren't calibrated for), her idle hunter on the hunt's map (`_idle_for`: kept,
        as after a park her retreat is, `_alarm_came`'s `parked`; its looks fail closed at a size its eyes can't read:
        the review of S1X-start-ld found none made there with the log blaming the size fix), as one that was being
        driven (whether the game is in front and whether someone plays her not asked; retreat_to_safety asks the ports
        all the same), through the one end handler (`_after`, the session's cancel ending it at her next look once it's
        set); none where none can be made, said why (her start's size fix had found the client at a size her eyes
        can't read, agent.build.SIZING; no hunter of her start's and no idle hunter on the hunt's map; a test seen in
        its cycle already, her window not known or over: `_lie_detector_next`, `_lie_detector`), how it came out kept
        all the same (blocked: a park wanted). Then the wait on it (`_halted`: the Truth Booth, its alarm unanswered
        `alarm_wait_s`, a stop asked, its clear with the session not resumable end it, as for a resume): whether its
        start is to be built again from scratch (True: HUNTING, a clear a resume would take)."""
        say = session.log
        session.lie_detectors += 1
        say(f"session: the Lie Detector at its start ({type(alarmed).__name__}: {alarmed}): its start stops there and "
            "the hunt waits on it, as on one in the hunt")
        if told is not None:
            told()
        at = getattr(alarmed, "at_start", None)
        hunter, why = getattr(at, "hunter", None), getattr(at, "why", None)
        own = hunter is not None  # (her start's: let go of after her retreat; her idle hunter is kept)
        if hunter is None and why is None:
            hunter, why = self._idle_for(session)
            if hunter is not None:
                say("session: no hunter of her start's made yet: her idle hunter drives her retreat (on the hunt's map "
                    f"{session.policy.map_id})")
        self._part = "her retreat from the Lie Detector at its start"
        if hunter is None:
            say(f"{retreats.LIE_DETECTOR.label}: nothing sent: {why}")
            self.done = Done(end=alarmed)
            self._came_out(Outcome(False, None, f"blocked: {why}", 0.0), LIE_DETECTOR_BY)
        else:
            if own:
                try:
                    hunter.vitals = None  # (no Vitals of its own: the features' one, as every hunter the loop drives)
                except AttributeError:
                    pass
            try:
                self._after(alarmed, FnActivity(SEGMENT, hunter, _never, rng=session.rng), session.cancel)
            finally:
                self.ports.notifier.flush(FLUSH_S)
                if own:
                    self._let_go(hunter)
            for by, made in self.done.made:
                session.retreats.append({"for": by, **made.record()})
        self._part = "the wait on the Lie Detector"
        return self._halted(session, between)

    def _idle_for(self, session: HuntSession) -> tuple[object | None, str | None]:
        """(a Lie Detector at the session's start with no hunter of its start's made yet: `_start_alarmed`) Her idle
        hunter to drive her retreat with (the loop's, `hunter`), on the hunt's map alone (one on another map has none
        of where she is), with no why; or none and why not, in words (no idle hunter: run_session called with no loop,
        the simulator's, or none built)."""
        if self.hunter is None:
            return None, "no hunter of her start's made yet, and no idle hunter to drive her with"
        if self.hunter_map != session.policy.map_id:
            return None, (f"no hunter of her start's made yet, and her idle hunter is on map {self.hunter_map}, not "
                          f"the hunt's {session.policy.map_id}")
        return self.hunter, None

    def _freeze(self, session: HuntSession) -> None:
        """Everything the session built left alone by the garbage collector from here on (gcstats.freeze: after its
        start, and after each resume's build, which collects the stack before), its OCR's models' load waited for first
        (OCR_WAIT_S at most), said; not with `session.freeze` off."""
        if not session.freeze:
            return
        warm = getattr(session.hunter, "ocr_warm", None)
        if warm is not None:
            warm.join(OCR_WAIT_S)
        frozen, took = gcstats.freeze()
        session.log(f"session: {frozen:,} objects frozen for the garbage collector in {1000 * took:.0f} ms")

    def _segment(self, session: HuntSession, between: Callable[[], None] | None) -> bool:
        """The session's next segment, and its end (see run_session): whether the session is to resume (`_halted`,
        after the Lie Detector), its stack to be built afresh once this has returned (`_resume`: nothing of this
        segment holds the stack before then). While it runs, the game sent behind is counted (FrontWatch, armed: its
        `check` on the segment's own hunter's looks, glances and failing looks) and a minimized game brought back by
        her looks too (the perception client's `restores`), both undone as it ends; taken over meanwhile, the session
        is over (`_taken_over`), the hard stop aside. The Lie Detector's pass dialog seen up at her looks or glances
        ends it there too (`_dialog_check`: PassDialogUp, a stop for later, no retreat, nothing more sent into it; the
        agent's ports alone)."""
        clock = self.ports.clock
        segment = session.segment()
        self.done = None
        self._part = "a segment"
        self._to(State.HUNTING, activity=segment.name)
        senses = getattr(segment.hunter, "senses", None)  # (its own hunter's: a stack built afresh at a resume too)
        hooks = [hook for hook in (getattr(senses, name, None) for name in ("checks", "glance_checks", "waits"))
                 if hook is not None]
        for hook in hooks:
            hook.append(self.front.check)
        # (the pass dialog seen up while she hunts: PassDialogUp at her next look or glance, nothing sent into it; the
        # agent's ports alone, the simulator's have no dialog; once, its start's own given it already: `_start_hunt`)
        dialog = [hook for hook in (getattr(senses, name, None) for name in ("checks", "glance_checks"))
                  if hook is not None and self._dialog_check not in hook] \
            if getattr(self.ports, "dialog", None) is not None else []
        for hook in dialog:
            hook.append(self._dialog_check)
        feed = getattr(senses, "feed", None)  # (the perception service's client: a minimized game brought back too)
        restores = hasattr(feed, "restores")
        if restores:
            feed.restores = True
        self.front.arm(True)
        try:
            end: SegmentEnd = segment.run()
        except Exception as e:
            end = segment.end_of(e)
        finally:
            self.front.arm(False)
            if restores:
                feed.restores = False
            for hook in hooks:
                if self.front.check in hook:
                    hook.remove(self.front.check)
            for hook in dialog:
                if self._dialog_check in hook:
                    hook.remove(self._dialog_check)
            if segment.record is not None:
                segment.record.ended = clock.monotonic()
        self._part = "a segment's end"
        if session.stop.now:  # (a hard stop: whatever ended it, the alarm up or not)
            return self._stopped_now(session, segment, end)
        if (taken := self.front.taken) is not None:  # (taken over: whatever else ended it, the alarm too)
            self._taken_over(session, segment, end, taken)
            return False
        gone = isinstance(end, Failed) and end.where == "game"
        if isinstance(end, (TimeUp, Failed)) and not gone and self.ports.alarm.info() is not None:
            # (the alarm wins over its time up, and over a failure: a look lost to the test's board, say)
            if isinstance(end, Failed):
                session.log(f"session: the hunt failed with the Lie Detector's alarm up ({end.where}: "
                            f"{type(end.exc).__name__}: {end.exc}): the Lie Detector's end")
            alarmed = client.LieDetectorAlarm("the Lie Detector alarm is up at the hunt's "
                                              + ("time up" if isinstance(end, TimeUp) else "failure"))
            alarmed.__cause__ = end.raised
            end = LieDetected(alarmed)
        if (isinstance(end, (TimeUp, Stopped)) and not session.stop.parks
                and not getattr(getattr(end, "stop", None), "held", False)):
            # (a held stop asked, its command ended: its end, its time up's too, with no park of the agent's own, a park
            # wanted, the guard's: `_held_posted`; `run --restart`'s, the new agent's)
            end = Stopped(_no_park_stop(session))
        if segment.record is not None:
            segment.record.end = end
        if isinstance(end, Failed):
            session.end(Over.GAME_GONE if gone else Over.ERROR)
            session.log(f"session: the hunt failed ({end.where}: {type(end.exc).__name__}: {end.exc})"
                        + (": no park, none wanted (after a relaunch she's at login or in town)" if gone else ""))
            if gone:
                self.wanted_park = None
            self._part = ""  # (said)
            raise end.exc
        if isinstance(end, TimeUp):
            session.end(Over.TIME_UP)
        elif isinstance(end, Stopped):
            session.end(Over.STOPPED)
        elif isinstance(end, HuntStopped):  # (with the alarm up too: the stop's own reason, no resume)
            session.end(Over.SAFETY_STOP if isinstance(end.stop, SafetyStop) else Over.STOP)
        try:
            self._after(end if isinstance(end, TimeUp) else end.raised, segment, session.cancel)
        finally:
            self.ports.notifier.flush(FLUSH_S)
        for by, made in self.done.made:  # (a park the alarm ended, then hers from it: both)
            session.retreats.append({"for": by, **made.record()})
        if isinstance(end, LieDetected):
            session.lie_detectors += 1
            self._part = "the wait on the Lie Detector"
            return self._halted(session, between)
        return False

    def _stopped_now(self, session: HuntSession, segment, end: SegmentEnd) -> None:
        """A hard stop asked (the session's Stop asked `now`: every input stopped): the session over (Over.STOPPED)
        whatever ended its segment, with no end handler (no page, no retreat, no park), no wait and no resume, said; no
        park wanted after it either (run_session drops any: the guard has none to make). What the segment's end was is
        kept in its record."""
        if segment.record is not None:
            segment.record.end = end
        self.done = Done(end=end.raised if end.raised is not None else getattr(end, "report", None))
        session.end(Over.STOPPED)
        session.log(f"session: {STOPPED_NOW} ({session.stop.by}): no park, no resume (its segment's end: {end.what}"
                    + ("" if end.raised is None else f", {type(end.raised).__name__}: {end.raised}") + ")")

    def _taken_over(self, session: HuntSession, segment, end: SegmentEnd, why: str) -> None:
        """The game sent behind its policy's focus_losses times within focus_loss_window_s while she hunted (FrontWatch:
        someone is using the PC; the owner's answer 2 of 2026-11-19): the session over (Over.TAKEN_OVER) whatever else
        ended its segment (a hard stop aside: `_stopped_now`), with no end handler (no retreat and no park: the person
        has the PC), no resume and no park wanted after it (she's the person's, as after a hard stop; nor at an alarm's
        clear: `_session_over`), said, and paged (TAKEN_TITLE: [alerts] hunt_stop, not critical: the person is at the
        PC); a stop its segment ended on as well (HuntStopped: the safety stop, out of darts, ...) said and paged as its
        own end handler would (its alert, critical, in words that say she stays), its recording kept, with no retreat.
        The front held since (`_front_taken`) until the next `ctl hunt`. Its segment's own end is kept in its record."""
        if segment.record is not None:
            segment.record.end = end
        self.done = Done(end=end.raised if end.raised is not None else getattr(end, "report", None))
        session.end(Over.TAKEN_OVER)
        self.wanted_park = None
        say = session.log
        own = "" if isinstance(end, (TakenOver, Stopped)) else (
            f"; its segment's end: {end.what}"
            + ("" if end.raised is None else f", {type(end.raised).__name__}: {end.raised}"))
        say(f"session: taken over ({why}): no retreat, no park, no resume{own}")
        stop = end.stop if isinstance(end, HuntStopped) else None
        title, critical, kind = TAKEN_TITLE, False, "hunt_stop"
        text = TAKEN_PAGE.format(why=why)
        if stop is not None:
            say(f"{stop.label}: {stop}. The hunt ends: taken over too, she stays where she is")
            telemetry.emit("event", kind=stop.event, text=str(stop))
            if (page := stop.page()) is not None:  # (its own page's title and alert, critical: the phone's too)
                title, critical, kind = page[0], True, alert_of(stop)
                text = f"gamelab stopped the hunt: {stop}. It was taken over too ({why}): she stays where she is."
        self._page_over(title, text, kind, say, critical=critical)
        if stop is not None and stop.keep_s:
            self.done.kept = alarm.keep_recent(stop.keep_s, stop.event.replace("_", "-"))
            say(f"{stop.label}: {self.done.kept}")

    def _taken_waiting(self, session: HuntSession, why: str) -> None:
        """(`_halted`: a hunt's resume's wait after a Lie Detector) The game sent behind its policy's focus_losses times
        within focus_loss_window_s, those of that wait counted from the agent's own bring-forward to look at its pass
        dialog on (FrontWatch.count, `_resume_front`; the call stated to the owner with run J's hand-off, (ii): run J's
        probe had the game pulled forward 26 times in 5 minutes there, the dialog left up, no loss counted): the session
        over (Over.TAKEN_OVER) as a segment's takeover has it (`_taken_over`): no retreat and no park of the agent's
        own (her retreat from the Lie Detector made already, the person has the PC), no resume, no park wanted after it
        (nor at an alarm's clear: `_session_over`), said, and paged (TAKEN_TITLE, TAKEN_PAGE: [alerts] hunt_stop, not
        critical); the front held since (`_front_taken`) until the next `ctl hunt`. What came of the session before it
        (`done`: her retreat from that Lie Detector) is kept; its cycle isn't handed over (`_handed`: a session taken
        over hands none over, `_own_cycle`), so the agent isn't halted on it after: with its pass dialog not seen gone
        (`_dialog_not_gone`), every park of hers is held till a look has it not up, this run's (the guard's, a quit's,
        a `ctl park`'s, a `ctl stop`'s: `park_unseen`, TAKEN_UNSEEN) and the next start's (the dialog kept for it,
        marker.UNSEEN, apart from any park: `_kept_unseen`), as the other ends of that wait hold them, the agent halted
        on its cycle (the review of ac3c5f24 found a quit's park kept after it with nothing said of the dialog, the next
        start's parks held only by a look that had seen it up), said and paged with the takeover (TAKEN_DIALOG: the
        agent waits on it with no bound then, and no page of the dialog's own comes, `_dialog_holds` not asked after
        it; the review of 43363950)."""
        session.end(Over.TAKEN_OVER)
        self.wanted_park = None
        unseen = self._dialog_not_gone() is not None
        if unseen:
            self._park_unseen, self._unseen_words = True, TAKEN_UNSEEN
        say = session.log
        say(f"session: taken over ({why}): no retreat, no park, no resume")
        page = TAKEN_PAGE.format(why=why)
        if unseen:  # (no page of the dialog's own comes after it: said with the takeover's, its wait having no bound)
            say(f"session: {TAKEN_DIALOG}")
            page = f"{page} {TAKEN_DIALOG[0].upper()}{TAKEN_DIALOG[1:]}."
        self._page_over(TAKEN_TITLE, page, "hunt_stop", say, critical=False)

    def _stopped_before(self, session: HuntSession) -> None:
        """A hard stop asked before a segment started (before its stack was built, none then; while it was built, its gc
        freeze, between segments): the session over (Over.STOPPED) with no segment run, no park and no resume, said;
        no park wanted after it, as `_stopped_now`."""
        self.done = Done()
        session.end(Over.STOPPED)
        session.log(f"session: {STOPPED_NOW} ({session.stop.by}) before its {'next' if session.segments else 'first'}"
                    " segment: no park, no resume")

    def _held_before(self, session: HuntSession) -> None:
        """A held stop asked before a segment started (its Stop asked with no park: `tour --loop`'s end; before its
        stack was built, none then; as it was built, its start cut short at its next step, plan or look; between
        segments): the session over (Over.STOPPED) with no segment run and nothing of the agent's own sent for it, a
        park wanted, the guard's, as that stop's end in a segment has it (`_segment`: StopAsked's `held`; `run
        --restart`'s, the new agent's): its line in capitals, its telemetry event, how it came out (`_came_out`: no
        retreat, for whom the stop)."""
        stop = _no_park_stop(session)
        self.done = Done(end=stop)
        session.end(Over.STOPPED)
        session.log(f"{stop.label}: {stop}. The hunt ends: {stop.ends} (before its "
                    f"{'next' if session.segments else 'first'} segment)")
        telemetry.emit("event", kind=stop.event, text=str(stop))
        self._came_out(outcome_of(None), str(stop))

    def _halted(self, session: HuntSession, between: Callable[[], None] | None) -> bool:
        """The wait after a segment ended on the Lie Detector, or its start did (`_start_alarmed`), the agent's HALTED
        (nothing here sends input but the window fix's Alt+Enter twice in its resume's wait on the pass dialog, its look
        not known with the game in front at another client size, by the fix's own gate: `_quit_fix`, as
        agent.states.State says it; the review of 130aef25 found these words saying none), the alarm looked at every
        TICK_S on the ports' clock, `between()` after each look,
        the cycle's record kept from the last look that had it up. It ends the session: the Truth Booth in the cycle
        (`forms`; paged: the map to confirm, Over.TRUTH_BOOTH), the alarm still up `alarm_wait_s` into the wait (paged,
        Over.UNANSWERED), neither with a park wanted after it (`_no_park`: she may not be where she was), taken over in
        its resume's wait (below: Over.TAKEN_OVER, `_taken_waiting`), a stop asked for (Over.STOPPED), or the alarm
        cleared with the session not resumable (`_no_resume`): each returns False. Or
        it returns True, HUNTING, with the session to resume (its stack built afresh next, once `_segment` has
        returned: `_resume`; its start built again from scratch after one at its start: run_session), RESUME_SETTLE_S
        after the clear and, unless a test was seen in the cycle, not before its warning's lead and UNSEEN_TEST_S more
        from its sighting (`_unseen_until`); a sighting meanwhile is waited out as one, `alarm_wait_s` counted from it.
        Not before the cycle's pass dialog is seen gone either (`_dialog_holds`: the owner's answer 2 of 2026-11-24's
        second round, not known counting as up, paged once if it's still up PASS_DIALOG_S after the clear), within the
        session's bounds (its time left, a stop). With the game behind or minimized then, only once its looks may bring
        it back without pulling it over anyone's typing (`_resume_waits`: Windows telling the foreground's changes, a
        key player up, nobody at the keyboard or mouse for FRONT_QUIET_S; the owner's answer 2 of 2026-11-19): HALTED
        meanwhile, its why saying so (RESUME_WAITS: the dialog's words, or the game's), nothing sent, the alarm, a stop
        and the time left looked at as before; and its pass dialog not known for that (its frames unfit to look at), the
        agent brings the game to the front itself to look once that rule lets it (`_resume_front`, not a move of hers:
        held to it all through its bring-forward, and none with the desktop locked), the resume waiting for a look since
        that has it gone for DIALOG_GONE_S (seen up, for its close, as above; sent behind again, the same again); from
        that bring-forward on, till this wait is over, each time the game is sent behind is a loss, as while a segment
        runs (FrontWatch.count; the call stated to the owner with run J's hand-off, (ii): run J's probe had the game
        pulled forward 26 times in 5 minutes, the dialog left up, no loss counted), but while its client is at a size
        the dialog isn't looked at (below: no look of the agent's own brings it back there, so none is counted till its
        next bring-forward), nor while its alarm is read up again (a new sighting, or the cycle seen again after its
        clear: the person answers it at the game, nothing of the agent's brings it forward then; none till its next
        bring-forward after the clear), HALTED's why saying so (RESUME_LOSSES), and its policy's focus_losses within
        focus_loss_window_s, a segment's before it among them, end the session taken over at its next look at the
        alarm, a hard stop aside, whatever else it reads (a stop asked, the takeover's own among it; a resume due, its
        count over before it's decided, so one told after that is no loss, as between segments: Over.TAKEN_OVER,
        `_taken_waiting`: no retreat, no park, none wanted after it, every park of hers held till a look has the pass
        dialog not up where it isn't seen gone, paged, the front held till `ctl hunt`, `_front_taken`); but
        with the client at a size the dialog isn't looked at and nothing of the agent's own sets right (`_kept_size`:
        the wrong resolution, say), none, the game in front or not, as no look comes there: HALTED's why saying so with
        the size and how to set it right (`idle_yours`; the review of 8b5753a1 found the game pulled over the person's
        window after every 10 s of quiet for the hunt's whole time, the resume never coming). Its
        pass dialog's look is followed at every read, its alarm up too (`_dialog_now`: when it was last seen up, for an
        unmoved quit's count from that last sighting, `_unmoved_since`). A
        session it ends once the alarm has cleared, or a stop ends whatever the alarm's last read, leaves the cycle
        (`_handed`: its record, when the wait began, when it cleared; None, up at its last read) for the agent's loop,
        whose HALTED on it waits out what a resume would have before it goes on (the agent's settle after the session
        reading the alarm once and taking it, as cleared then where its wait didn't see it clear, wherever that read has
        it gone: `_settle`, `_take_cycle`; a hard stop's, kept for its `ctl resume`: `_own_cycle`; one taken over hands
        none over)."""
        try:
            return self._halted_wait(session, between)
        finally:  # (its losses, counted from the agent's own bring-forward in it, no more: a resumed segment's own)
            self.front.count(False)

    def _halted_wait(self, session: HuntSession, between: Callable[[], None] | None) -> bool:
        """(`_halted`, which stops its losses' count as it ends, and before a resume is decided) The wait itself, its
        looks at the alarm every TICK_S: whether the session is to resume."""
        clock, policy, say = self.ports.clock, session.policy, session.log
        began, began_wall = clock.monotonic(), clock.time()
        waited_from = began  # (`alarm_wait_s` counted from: the halt, or the cycle seen again after a clear)
        info, cleared = self.ports.alarm.info(), None
        waits_said: str | None = None  # (its resume waiting for the game: why, as said last)
        self._to(State.HALTED, Halt.LIE_DETECTOR, why=HALTED_WHY)
        say(f"session: halted on the Lie Detector: its alarm waited for {policy.alarm_wait_s:g} s at most")
        while True:
            now_info, now = self.ports.alarm.info(), clock.monotonic()
            self._alarm_read(now_info)
            self._dialog_now()  # (its pass dialog followed, its alarm up too: its last sighting, `_dialog_up_at`)
            if now_info is not None:
                if cleared is not None:  # (up again after its clear: a wait for the game didn't eat this one's time)
                    waited_from = now
                if waits_said is not None:  # (its resume's wait for the game over: the alarm's again)
                    waits_said = None
                    self._to(State.HALTED, Halt.LIE_DETECTOR, why=HALTED_WHY)
                info, cleared = now_info, None
                # (its losses counted no more while its alarm is up, a new sighting or the cycle seen again after its
                # clear: the person answers it at the game, nothing of the agent's brings the game forward then, as
                # none counts in a segment through a Lie Detector; again from its own next bring-forward after the
                # clear, `_resume_front`. The review of ac3c5f24 found the person's Alt+Tabs while answering one seen
                # again taking the hunt over, its alarm up, each said as brought back by the agent's look)
                self.front.count(False)
            if (taken := self.front.taken) is not None and not session.stop.now:  # (taken over in its resume's wait:
                self._taken_waiting(session, taken)  # FrontWatch.count; a hard stop's end is its own, as in a segment)
                return False
            if info is not None and TRUTH_BOOTH in (info.get("forms") or ()):
                session.end(Over.TRUTH_BOOTH)
                self._page_over("MapleStory: Truth Booth", "Truth Booth: the hunt is over; clear the alarm and "
                                "confirm the map", "truth_booth", say)
                self._no_park(say, "she may be on another map")
                return False
            if session.stop.asked():
                # (the takeover's own stop, TAKEN_BY, its loss told on the desktop's thread since the read above:
                # the takeover's end all the same, the hard stop aside, as `_segment` takes it whatever ended the
                # segment; the review of ac3c5f24 found it taken for a plain stop there, no takeover page, the park
                # her retreat left wanted kept, the cycle handed over and the agent halted on it, `ctl hunt` refused)
                if (taken := self.front.taken) is not None and not session.stop.now:
                    self._taken_waiting(session, taken)
                    return False
                session.end(Over.STOPPED)
                say(f"session: stopped while halted ({session.stop.by}): no resume")
                # (its cycle handed over whatever its alarm's last read: cleared at this one, now; up still, None, the
                # agent's settle after the session reading it once and deciding, `_settle`: the minor of run I's
                # hand-off found a clear in that instant, or at this read, going IDLE, its pass dialog's wait skipped;
                # the review of cf1c4bfc, one between two reads of it there)
                if cleared is None and now_info is None:
                    cleared = now
                self._handed = (info, began_wall, cleared)
                return False
            if now_info is not None:
                if now - waited_from >= policy.alarm_wait_s:
                    session.end(Over.UNANSWERED)
                    self._page_over("MapleStory: the Lie Detector unanswered",
                                    f"The Lie Detector wasn't answered in {policy.alarm_wait_s / 60:g} minutes: the "
                                    "hunt is over", "lie_detector", say)
                    self._no_park(say, UNANSWERED_NO_PARK)
                    return False
            else:
                if cleared is None:
                    cleared = now
                    say(f"session: the Lie Detector's alarm cleared {now - began:.1f} s into the wait")
                    if not session.can_resume(now):
                        self._handed = (info, began_wall, cleared)
                        self._no_resume(session, now)
                        return False
                unseen = _unseen_until(info, began_wall)
                if now - cleared >= RESUME_SETTLE_S and (unseen is None or clock.time() >= unseen):
                    if not session.can_resume(now):
                        self._handed = (info, began_wall, cleared)
                        self._no_resume(session, now)
                        return False
                    # (its pass dialog not seen gone: the Lie Detector not over for her moves yet; then the game)
                    waits = self._dialog_holds(cleared)
                    # (not known at a client size the dialog isn't looked at and the window fix won't set right: no
                    # look comes there, the game in front or not, so nothing of the agent's own brings it forward for
                    # one, `_resume_front`, and the words say the size, not the game's rule: the review of 8b5753a1)
                    size = self._kept_size() if waits == DIALOG_UNKNOWN else None
                    if size is not None:  # (no look of its own there, so none brings the game back: no loss counted,
                        self.front.count(False)  # its next bring-forward's once the size is set right, `_resume_front`)
                    if waits is not None and self._out_of_view():  # (not known for the game behind or minimized: the
                        game = None if size is not None else self._resume_waits()  # agent brings it to the front
                        if game is None:  # itself to look, by the resume's own rule, its words the game's meanwhile;
                            self._resume_front(say)  # at that size none, said once)
                        waits = game or waits
                    waits = waits or self._resume_waits()
                    if waits is not None:  # (the game behind: HALTED, nothing sent, its why said once while it holds)
                        shown = (f"{waits}; {idle_yours(size)}" if size is not None and waits == DIALOG_UNKNOWN else
                                 waits)
                        if self.front.counting and policy.focus_losses:  # (its losses counted: the takeover rule)
                            shown += "; " + RESUME_LOSSES.format(losses=policy.focus_losses,
                                                                 window=policy.focus_loss_window_s)
                        if shown != waits_said:
                            waits_said = shown
                            say(f"session: its resume waits: {shown}")
                            self._to(State.HALTED, Halt.LIE_DETECTOR, why=f"{RESUME_WAITS}: {shown}")
                        if waits == DIALOG_UNKNOWN and self._in_view():  # (in front, another size: the window fix)
                            self._quit_fix(RESUME_DIALOG_WAIT)
                    else:
                        # (its losses counted no more from here, before the resume is decided: one told before it has
                        # the takeover set already, in the same hold of FrontWatch's lock as it's counted, so the
                        # session resumes only with none counted, and one told after it is no loss, as between
                        # segments, the resumed segment's own count next. The review of ac3c5f24 found the third told
                        # as the resume's HUNTING was told, its count on till the wait's end: the session resumed with
                        # the takeover counted, and a start the Lie Detector stopped built again from scratch, the
                        # takeover's plain stop asked, her start's looks and plans let through)
                        self.front.count(False)
                        with self._holding():  # (HUNTING with no stop asked and no takeover, at once: a stop from then
                            resumed = not session.stop.asked() and self.front.taken is None  # on is the hunt's; said
                            if resumed:                                                     # after it)
                                self._to(State.HUNTING, activity=SEGMENT)
                        if not resumed:  # (a stop asked, or a takeover counted, as it was to resume: it ends it here,
                            continue     # as above)
                        session.resumes += 1
                        say(f"session: resumed ({session.resumes}) {now - began:.1f} s after the halt: "
                            f"{session.left_s(now) / 60:.1f} minutes left")
                        return True
            if between is not None:
                between()
            self._nap(TICK_S)  # (a quit's or a restart's watch on the keyboard and mouse looking meanwhile: `_nap`)

    def _resume_waits(self) -> str | None:
        """(a resume after an answered Lie Detector: `_halted`) Why the session doesn't go to HUNTING yet, in words
        (None: it may): with the game in front, never (decision 2: RESUME_SETTLE_S after the clear); behind or
        minimized, until its looks may bring it back without pulling it over anyone's typing: Windows telling the
        foreground's changes (FrontWatch.heard), a key player up (the ports' input and its mutex held: `_player_held`)
        and nobody at the keyboard or mouse for FRONT_QUIET_S (the desktop's `input_age`; not known: someone is). The
        person answered the test at the PC seconds before; the resumed segment's looks then go by the agent's gate
        (`front_refused`), asked again at each look, as does all of a start built again after one at its start
        (`_start_again`). Its words carry no input age (said once while they hold)."""
        try:
            front = self.ports.window.in_front()
        except Exception:
            front = None
        if front is True:
            return None
        behind = "the game isn't in front" if front is False else "whether the game is in front isn't known"
        if not self.front.heard:
            return (f"{behind} and Windows tells nothing of the foreground's changes: the hunt resumes once the game "
                    "is in front")
        if self.ports.input.up() is not True or not self._player_held():
            return f"{behind} and no key player is up: the hunt resumes once the game is in front"
        age = self._input_age()
        if age is None:
            return (f"{behind} and whether the keyboard or mouse is in use can't be told: the hunt resumes once the "
                    "game is in front")
        if age < FRONT_QUIET_S:
            return (f"{behind} and the keyboard or mouse is in use: the hunt resumes once it's in front, or "
                    f"{FRONT_QUIET_S:g} s after the last input, brought back then")
        return None

    def _resume_front(self, say: Callable[[str], None]) -> bool:
        """(a resume's wait after a Lie Detector, its pass dialog not known for the game behind or minimized, the
        resume's own rule letting the game be brought back: `_halted`, `_resume_waits`) The game brought to the front by
        the agent itself to look at the dialog (LOOK_FRONT: not a move of hers; the owner's answers 2 of 2026-11-19,
        the game sent behind brought back once nobody has used the keyboard or mouse for FRONT_QUIET_S, and 2 of
        2026-11-24's second round), through the gate (`front_refused`, and window.bring_to_front's), a minimized one
        restored (the ports' window `bring_forward`), when kept (`_fronted_at`: no look before it says anything of the
        dialog now, so the resume waits for a look since that has it gone DIALOG_GONE_S: `_dialog_not_gone`), said;
        not brought there, why said once a change. The gate holds that bring-forward to the quiet rule all through it
        (`_looking`: `front_refused` asks `_front_quiet` at its first ask and at every look of its wait under Windows'
        foreground lock, before its switch, as for a quit's look; none held it in the session's wait, so a person
        typing in another window had the game switched in front of them); none tried with the desktop locked or that
        not known (`_lock_why`: its frames unfit, the bring-forward mends nothing there and each try waited
        ports.FRONT_WAIT_S, the session's looks at the alarm and a stop held up as long), nor with the client at a size
        the dialog isn't looked at and nothing of the agent's own sets right (`_kept_size`: the wrong resolution, say,
        where no look follows it, as a quit's and the agent's own look make none there; a minimized game whose size
        isn't known yet restored once, its size read then: the review of 8b5753a1 found the game pulled over the
        person's window after each 10 s of quiet for the hunt's whole time, the resume never coming). From its first
        bring-forward on, each time the game is sent behind is a loss, as while a segment runs, till the wait is over
        (FrontWatch.count: set as one begins, so a departure Windows tells after its word of the return counts however
        soon it comes, and kept where it came; `_halted` stops it as the wait ends, before a resume is decided, while
        its alarm is read up again, and at such a size, a minimized game's found there by its restore), and once its
        takeover is counted its gate lets none more through
        (`_front_quiet`), the session taken over then (`_taken_waiting`: the call stated to the owner with run J's
        hand-off, (ii); at 1366x768 run J's probe had the game pulled forward 26 times in 5 minutes, the person sending
        it behind each time, the dialog left up, no loss counted). Whether it came. The review of S1Z-ld-dialog found
        the resume never coming with the game behind, the dialog's look not known, nothing bringing it forward to look;
        the review of its fixes, the two above."""
        forward = getattr(self.ports.window, "bring_forward", None)
        why = "the window port can't bring it forward" if forward is None else self._lock_why() or self._kept_size()
        came = False
        if why is None:
            self._looking = True
            counting = self.front.counting
            try:
                why = self.front_refused()
                if why is None:
                    self.front.count(True)  # (its losses counted from its bring-forward on: a departure Windows
                    came = bool(forward())  # tells after its word of the return, as it comes, among them)
            except Exception as e:
                came, why = False, f"Windows didn't bring it there ({type(e).__name__}: {e})"
            finally:
                self._looking = False
                if not came and not counting:  # (none of the agent's own has come in this wait: none counted yet)
                    self.front.count(False)
            if came:
                self._fronted_at, self._front_clear = self.ports.clock.monotonic(), False
                self._said = {key for key in self._said if key[:1] != ("resume front",)}  # (said again after it)
                say(f"session: {LOOK_FRONT}")
                return True
            why = why or "Windows didn't bring it there"
        if ("resume front", why) not in self._said:
            self._said.add(("resume front", why))
            say(f"session: the game not brought to the front to look at the Lie Detector's pass dialog ({why})")
        return False

    def _resume(self, session: HuntSession) -> None:
        """(run_session, once `_halted` has gone to HUNTING to resume and `_segment` has returned) The session's stack
        built afresh on its perception client and eyes (HuntSession.rebuild: nothing sent, no window touched), said;
        its hunter told (`on_build`: the features' and the agent's hooks), the one before let go of (`_let_go`: its
        client is the new one's, so none is closed), a gc freeze that collects it (`_freeze`: nothing holds it now), the
        new hunter stoppable. A hard or a held stop asked since (agent.session.Stop.stopping): nothing built (the
        loop's `_stopped_before` or `_held_before` next); one asked while it builds lets it end, nothing sent, and no
        segment runs after it. What fails in the build ends the session (Over.BUILD_FAILED) and goes on raised, the
        stack before the session's still."""
        if session.stop.stopping() is not None:
            return
        self._part = "the resume's build"
        session.log("session: her hunter, navigator and tour built afresh on its perception client and eyes: nothing "
                    "she perceived before the Lie Detector is kept")
        try:
            before = session.rebuild()[0]
        except BaseException:
            session.end(Over.BUILD_FAILED)
            raise
        if self._on_build is not None:
            self._on_build(session.hunter)
        self._let_go(before, session.hunter)
        del before
        self._part = "its gc freeze"
        self._freeze(session)
        session.hunter.stoppable = True

    def _no_resume(self, session: HuntSession, now: float) -> None:
        """The Lie Detector's alarm cleared, the session not resumable: over (Over.LIE_DETECTOR with resume off, else
        Over.TIME_UP: under the shortest segment left), and no park of the Supervisor's own: unless her retreat got
        her there, a park wanted (AFTER_LIE_DETECTOR), the guard's to make."""
        over = Over.LIE_DETECTOR if not session.policy.resume else Over.TIME_UP
        session.end(over)
        out = self.last_outcome
        if out is None or not out.there:
            self.wanted_park = WantedPark(AFTER_LIE_DETECTOR, False, self.ports.clock.time(), LIE_DETECTOR_WANTED)
        session.log(f"session: no resume ({'resume off' if over is Over.LIE_DETECTOR else 'too little time left'}"
                    f", {session.left_s(now):.0f} s): she stays where her retreat left her"
                    + ("" if self.wanted_park is None else "; a park wanted, the guard's"))

    def _no_park(self, say: Callable[[str], None], why: str) -> None:
        """A session over with no park wanted after it (the Truth Booth, the Lie Detector unanswered: `why`), though
        her retreat left one (`wanted_park`, by how it came out): dropped, said."""
        if self.wanted_park is not None:
            say(f"session: no park wanted after it ({why}), not the one her retreat left ({self.wanted_park.why})")
            self.wanted_park = None

    def _page_over(self, title: str, text: str, kind: str, say: Callable[[str], None], critical: bool = True) -> None:
        """A session's end paged (`critical`, alert `kind`), said; a page lost is said and stops nothing."""
        say(f"session: {text}")
        try:
            self.ports.notifier.page(title, text, critical, kind)
        except Exception as e:
            say(f"page: not sent ({type(e).__name__}: {e}): {title}")

    # --- the agent: its loop --------------------------------------------------------------------------------------

    def loop(self) -> None:
        """The agent (see the top), on this thread (its controller thread) until `shutdown`: the crash marker read
        (an agent that died hunting, parking or retreating: an urgent park wanted) and the features' `on_start`, then
        HALTED on the Lie Detector if its alarm is up, else WAITING; then a tick every TICK_S on the ports' clock (a
        quit's or a restart's watch on the keyboard and mouse looking between them every QUIET_LOOK_S while one of the
        agent's own Lie Detector clicks may be played: `_nap`). What
        fails in its own machinery is said and halts it (HALTED(ERROR); halted already, its halt kept: `_broke`);
        Ctrl+C and the like go on raised. It returns once the agent's end is asked, the running activity cancelled
        first, nothing sent after it. While it runs, the process's gate on bringing the game forward is its own
        (window.set_front_gate: `front_refused`), dropped as it ends."""
        with self._lock:
            if self._looping:
                raise RuntimeError("the agent's loop runs once at a time")
            self._looping = True
        window.set_front_gate(self.front_refused)  # (this process's: nothing of it brings the game forward past it)
        try:
            self._start()
            while self._quit is None:
                try:
                    self._tick()
                except Exception as e:
                    self._broke(e)
                if self._quit is None:
                    self._nap(TICK_S)  # (its watch on the keyboard and mouse looking meanwhile where a click may play)
        finally:
            self._end()

    def shutdown(self, why: str) -> None:
        """The agent's end (`python -m gamelab run`'s: `ctl stop --quit` once its park is over, Ctrl+C, Windows' session
        ending), from any thread: the running activity cancelled (a session's stop asked `now`: no park; a park's or a
        retreat's cancel), nothing sent after it, nothing brought forward by the process's gate from then
        (`front_refused`, whatever the state), and the loop returns at its next tick. Nothing is cut here: the agent
        stops its player next (control.client.cut_running, not with the alarm up)."""
        with self._lock:
            if self._quit is None:
                self._quit = why
            if self.session is not None:
                self.session.stop.ask(f"the agent stopping ({why})", now=True)
            if self._cancel is not None:
                self._cancel.set()

    def post(self, cmd, timeout: float | None = None) -> Reply:
        """A command (`submit`) and its reply (`answer`), from any thread but the loop's own (the control pipe's)."""
        return self.answer(self.submit(cmd), timeout)

    def answer(self, ticket: Ticket, timeout: float | None = None) -> Reply:
        """A command's reply, its ticket's (`submit`'s; the agent's hard stop submits it, holds its player, then waits
        here), from any thread but the loop's own: Status and Guard have theirs at once, a stop or a park once her park
        is over (STOP_SAY_S at most, and REPLY_S more), a `ctl stop --quit` once it's over (QUIT_SAY_S at most: a Lie
        Detector come in it waited out, the owner's answer 1 of 2026-11-24), `run --restart`'s at its end (RESTART_SAY_S
        at most: no wait for the game, but for what moves her as it came and a Lie Detector under way; one whose new
        agent won't take her park over, a quit's from its posting, `_first_park`, and one taken as a quit since, as it
        waits, a quit's in all: `_as_quit`, `_takes_over`), the rest REPLY_S
        at most; past that, a reply that says what's going on (the command stands; a quit's, that she isn't known to be
        parked, with the alarm's words if it's up: agent.main asks the agent's end after it all the same; a stop's or a
        park's waiting with a `ctl stop --quit` whose wait goes on past its own, what it waits with, `_with_quit`: the
        minor of run H's hand-off found it told "no answer ...: it stands", the quit going on as asked), a hunt's as
        `_hunt_unanswered` has it."""
        quit_ = isinstance(ticket.cmd, Stop) and ticket.cmd.quit
        again = timeout is None and quit_ and ticket.cmd.restart  # (taken as a quit as it waits: a quit's bound)
        if timeout is None:
            timeout = (REPLY_S if not isinstance(ticket.cmd, (Stop, Park, HardStop)) else
                       (RESTART_SAY_S if ticket.cmd.restart else QUIT_SAY_S) if quit_ else STOP_SAY_S + REPLY_S)
        reply = ticket.wait(timeout)
        if reply is None and again and not ticket.cmd.restart:
            reply = ticket.wait(QUIT_SAY_S - timeout)
            timeout = QUIT_SAY_S
        if reply is not None:
            return reply
        if isinstance(ticket.cmd, Hunt):
            return self._hunt_unanswered(ticket, timeout)
        if quit_:
            return Reply(False, f"no answer in {timeout:g} s ({self._state_text()}): she isn't known to be parked"
                         + ("" if not self._alarm_up() else f"; {self._alarm_stays()}"))
        with self._lock:
            if ticket.answered:  # (answered as its wait ran out)
                return ticket.reply
            wait = self._quitting
            if wait is not None and ticket in wait.tickets:
                return self._with_quit(ticket.cmd, wait)
            ends = [t for t, _ in self._end_tickets]  # (beside a quit at an activity's end: her hunt's stop, say,
            if any(t is ticket for t in ends) and any(getattr(t.cmd, "quit", False) for t in ends):  # answered by it)
                return self._with_quit(ticket.cmd)
        return Reply(False, f"no answer in {timeout:g} s ({self._state_text()}): it stands")

    def _hunt_unanswered(self, ticket: Ticket, timeout: float) -> Reply:
        """A hunt's reply past `timeout` (the review of C29: "it stands" read as a refusal let a hunt start that
        nothing followed or ended): its session known as running (its stack still being built: `_fit_start` waits up
        to 180 s for a client set right) stands, the reply not ok but carrying its session's number (`hunt`: `ctl
        hunt --wait` and `tour --loop` follow it as taken); one not known as running by then (the loop busy, not taken
        yet) is withdrawn, never started after it (`_on_hunt`, `_start_hunt`: its asker told so, or gone), so a reply
        with no number never leaves a hunt standing. Decided under the lock in which its session is made known as
        running, or a hunt waiting for the game queued: one or the other."""
        with self._lock:
            if ticket.answered:
                return ticket.reply
            if ticket.hunt is not None:
                return Reply(False, f"no answer in {timeout:g} s ({self._state_text()}): her stack still being built, "
                                    "the hunt stands", hunt=ticket.hunt)
            ticket.withdrawn = True
            if ticket in self._queue:
                self._queue.remove(ticket)
        self.log(f"agent: a hunt not started in {timeout:g} s withdrawn ({self._state_text()})")
        return Reply(False, f"no answer in {timeout:g} s ({self._state_text()}): the hunt not started, withdrawn (`ctl "
                            "hunt` again)")

    def submit(self, cmd) -> Ticket:
        """A command posted, from any thread (the loop's own too: it returns at once), its reply on the ticket once
        there is one. Status and Guard are answered at once. What can't wait for the loop is done at once, under the
        lock that the loop's transitions take: a hard stop (Stop(now=True), HardStop) asks the running session's stop
        `now`, sets the running retreat's or park's cancel, answers every command still waiting for the loop as
        overtaken (OVERTAKEN: dropped, a `ctl resume` among them too), shuts the process's gate (control.client.
        stop_all: every send, submit and splice refused from then until `ctl resume`) and then cuts every plan (the
        alarm up too); `ctl stop` asks a hunting session's stop and cuts its plans (not with the alarm up), or sets a
        park's or a retreat's cancel while one runs; a held stop (`tour --loop`'s end) does so for the hunt it names
        alone, with no park of the agent's own, or withdraws it, or has it never start (`_held_posted`: answered at
        once, but where it ends an activity of that hunt's: its session's, or the agent's after it); a hunt sets a
        running park's cancel (the hunt's next). A hunt or a park the state refuses (a hunt running, stopped by hand,
        another hunt asked for first, a held one whose stop came first) is answered at once; the rest wait for the
        loop. While a `ctl stop --quit` waits for the game (`_quitting`), a stop or a park waits with it, answered as it
        is (told so at once while it waits out a Lie Detector, its reply minutes on maybe: `_with_quit`, and so past its
        own wait, `answer`), and a hunt is refused at once (QUITTING, by the rule her park goes by then,
        `_quitting_words`: `_quit_posted`; so from the quit's taking on, whatever runs for it, never cancelling it:
        `_hunt_posted`); while its park runs, or her retreat from the Lie
        Detector come in its wait, a park waits so too, but a plain `ctl stop` stops that park or retreat where she is
        at her next look, as it stops any (`_stops_quits_own`, `_stop_posted`: answered with the quit; the review of
        S1X-quit found it held back with the quit, her park run whole). Once the agent's end is asked (`shutdown`, or a
        `ctl stop --quit` answered: `_quit_said`) every command is answered so at once, but a hard stop still shuts the
        gate and cuts every plan first (the alarm up too: the agent's end cuts nothing with it up), what runs cancelled
        as the end has it, and leaves no park wanted, none kept for the agent's next start either, its crash marker
        written so after the cut (`_unkeep`: owner question 73; the review of S1X-quit found one asked as the agent
        shut down, after its loop's end, leaving the park kept). A `ctl resume` waits for the loop only with a halt to
        lift (`_resume_posted`). `run --restart`'s quit whose new agent won't take her park over is a `ctl stop --quit`
        from its posting on (`_first_park`: she parks first, said)."""
        ticket = Ticket(cmd)
        if isinstance(cmd, Status):
            ticket.answer(Reply(True, self._state_text(), self.snapshot().as_dict()))
            return ticket
        if isinstance(cmd, Guard):
            ticket.answer(self._guard(cmd.mode))
            return ticket
        cut, with_alarm, ending, said, late = False, False, None, None, False
        hard = isinstance(cmd, HardStop) or (isinstance(cmd, Stop) and cmd.now)
        by = CTL_STOP_NOW if isinstance(cmd, Stop) and cmd.by == CTL_STOP else getattr(cmd, "by", None)
        with self._lock:
            ended = self._quit or self._quit_said
            first = None if ended is not None or hard else self._first_park(ticket)  # (a restart taken as a quit)
            if ended is not None:
                ending = Reply(hard, ("every plan cut; " if hard else "") + f"the agent is stopping ({ended})")
                if hard:  # (the person asked for every input to stop: so it is, the agent's end or not)
                    if self.session is not None:
                        self.session.stop.ask(f"the agent stopping ({ended})", now=True)
                    if self._cancel is not None:
                        self._cancel.set()
                    said = client.stop_all(by)  # (before the cut: nothing handed over after it)
                    cut = with_alarm = late = True
                    # (none after a hard stop: no park, nor a pass dialog's hold, for its next start either, `_unkeep`)
                    self.wanted_park, self._hard_end = None, True
            elif hard:
                said = self._hard_posted(ticket, by)
                cut, with_alarm = True, True  # (the person asked for every input to stop)
            elif isinstance(cmd, Stop) and cmd.held is not None:
                cut, said = self._held_posted(ticket, cmd)
            elif self._quitting is not None and isinstance(cmd, (Stop, Park, Hunt)) and not self._stops_quits_own(cmd):
                self._quit_posted(ticket)
            elif isinstance(cmd, Stop):
                cut = self._stop_posted(ticket, cmd.by)
            elif isinstance(cmd, Hunt):
                self._hunt_posted(ticket)
            elif isinstance(cmd, Park):
                self._park_posted(ticket)
            elif isinstance(cmd, Resume):
                self._resume_posted(ticket)
            else:
                ticket.answer(Reply(False, f"not a command the agent takes: {type(cmd).__name__}"))
        if first is not None:
            self.log(f"agent: `{RUN_RESTART}`: {first}")
        if said is not None:
            self.log(f"agent: {said}")
        if cut:
            self._cut(with_alarm)
        if late:
            self._unkeep()
        if ending is not None:
            ticket.answer(ending)
        return ticket

    def request_park(self, by: str = "the guard") -> None:
        """A park asked for (the guard's pass, from the loop's own thread: never made inside it), made after the
        features' tick if the agent is IDLE then, else dropped, said."""
        with self._lock:
            self._park_wanted = by

    def snapshot(self) -> Snapshot:
        """The agent now (agent.states.Snapshot), from any thread: its state, its session's summary, how her last
        retreat came out, the park it wants, the guard's mode, the alarm's record, its map, why it waits, is halted or
        its hunt stands still, what runs, each feature's `status()` by its name (one that fails says so), how its last
        session ended and whether a hunt asked for while the game was away waits (`ctl hunt --wait` follows them), and
        what a `ctl stop --quit` or `run --restart` taken waits on (`_quit_status`)."""
        with self._lock:
            state, halt, why, activity = self.state, self.halt, self.why, self.activity
            session, out, want, map_id = self.session, self.last_outcome, self.wanted_park, self._map_now()
            last_hunt, asked = self.last_hunt, self._queued_hunt is not None
        care = {}
        for feature in self.features:
            status = getattr(feature, "status", None)
            if status is None:
                continue
            name = getattr(feature, "name", type(feature).__name__)
            try:
                care[name] = status()
            except Exception as e:
                care[name] = {"error": f"{type(e).__name__}: {e}"}
        summary = None
        if session is not None:
            left = None if session.deadline is None else round(session.left_s(self.ports.clock.monotonic()), 1)
            summary = {"map": session.policy.map_id, "minutes": session.policy.minutes, "left_s": left,
                       "segments": len(session.segments), "resumes": session.resumes,
                       "lie_detectors": session.lie_detectors, "over": None if session.over is None else
                       session.over.value}
        try:
            info = self.ports.alarm.info()
        except Exception:
            info = None
        return Snapshot(state, halt, summary, None if out is None else out.said(),
                        None if want is None else dataclasses.asdict(want), self._guard_mode(), info, map_id, why,
                        activity, care or None, None if last_hunt is None else dict(last_hunt), asked,
                        self._quit_status())

    # --- at once, as a command is posted (the lock held) --------------------------------------------------------

    def _hard_posted(self, ticket: Ticket, by: str) -> str | None:
        """A hard stop asked: the session's stop asked `now` (its cancel set with it), the running retreat's or park's
        cancel set, every command posted before it and still waiting for the loop answered (OVERTAKEN) and dropped, so
        none is taken after it (a `ctl resume` would undo it: only one posted after it may), a `ctl stop --quit` or
        `run --restart` among them taken no more (`_quit_dropped`), the process's gate shut
        last, before the cut (control.client.stop_all: what any thread hands the player from then on refused, the
        session's stop `now` already, so a segment or a start it ends is the hard stop's), and HALTED(STOPPED) once the
        loop is back (`_halt_stopped`). Returns stop_all's words for the log (a bring-forward under way past
        client.ACT_WAIT_S), or None."""
        if self._hard is None:
            self._hard = by
        self._hard_tickets.append(ticket)
        overtaken, self._queue = self._queue, deque()
        for queued in overtaken:
            queued.answer(Reply(False, f"{OVERTAKEN} ({by}): nothing is sent until `ctl resume`"))
        if any(getattr(queued.cmd, "quit", False) for queued in overtaken):
            self._quit_dropped()
        if self.session is not None:
            self.session.stop.ask(by, now=True)
        if self._cancel is not None:
            self._cancel.set()
        return client.stop_all(by)

    def _quit_dropped(self) -> None:
        """(the lock held: a hard stop, `_hard_posted`) A `ctl stop --quit` or `run --restart` posted and not taken by
        the loop yet, overtaken by it (answered OVERTAKEN, dropped): no quit taken any more by the Supervisor, unless
        another still waits (taken by the loop, `_quitting`, which the hard stop answers, `_halt_stopped`, its words
        kept, a restart taken as a quit's why the new agent won't park her among them; or being taken by it, from its
        taking to its wait's making, `_taking_quit`: the review of 130aef25 found a hard stop landing between those two
        holds of the lock clearing `_quit_at` under it, the loop failing on it, HALTED(ERROR) and paged critical, and
        that quit never answered; or at an activity's end beside a hunt's stop, `_end_tickets`, answered at that end):
        when it was taken, how she came out then, its watch on the
        keyboard and mouse, and `run --restart`'s or a restart taken as a quit's marks dropped (`_took_quit`,
        `_first_park`), so its hunts are taken after `ctl resume` (`_hunt_posted`, `_on_hunt`, `_start_hunt`) where the
        Supervisor runs on. The live agent doesn't: agent.main asks for its end once a quit's reply is in, OVERTAKEN
        among it ("...; the agent stops now", the agent's end refusing every command but a hard stop from then), as the
        quit asked. The minor of run I's hand-off had found every `ctl hunt` refused "the agent is stopping" after `ctl
        resume`: that is that end (the review of cf1c4bfc)."""
        if (self._quitting is not None or self._taking_quit
                or any(getattr(t.cmd, "quit", False) for t, _ in self._end_tickets)):
            return
        self._quit_at = self._quit_since = self._quiet = self._first = self._quit_size = None
        self._restarting = self._first_after = False
        self._quit_why, self._quit_in_use, self._quit_in_front, self._quit_fronts = None, False, False, 0

    def _stop_posted(self, ticket: Ticket, by: str, park: bool = True) -> bool:
        """`ctl stop` by the state (see the top); whether its plans are cut (not with the alarm up: `_cut`). A session
        known in any state but its park's, its retreat's or its wait's on the Lie Detector (HALTED) is a hunt's. A park
        or a retreat is running only while its cancel is held (`_to` takes it, `_ended` lets go of it, the state left as
        it was till the loop's next `_to`): one over already is the loop's to answer by the state it moves to next, not
        the end of whatever activity comes after it. `park` False (a held stop's, `_held_posted`: its session's alone):
        the session's stop asks no park (agent.session.Stop: StopAsked's `held`, a park wanted, the guard's), and sets
        the session's cancel with it (Stop.ask), so a retreat or park of its session's that begins after it never starts
        (asked HUNTING as her time up's park was about to begin, the review of S1T-agent found that park run whole); a
        park running at its end is stopped where she is with the guard not stood down: the park stays wanted. A quitting
        stop (`ctl stop --quit`, Stop's `quit`) is a hunt's as `ctl stop`'s (her hunt's stop parks her at its next look
        with the game in front; with it behind, the agent brings it there itself at once, the owner's answer 3 of
        2026-11-25, the stop ending with no retreat once QUIT_WAIT_S from the quit's taking is over:
        `_quit_hunt`; asked as its stack is built, its start goes on as any hunt's start does, bringing the game
        forward, and she parks at its first look), its reply promising no park of the guard's (`_said_hunt_quit`);
        parking or retreating, that park or retreat goes on to its end, neither stopped nor cut (she parks whenever she
        can be parked: the owner's answer 2 of 2026-11-22; a session's retreat its last, no resume after it); answered,
        as each at its end, by `_quit_answer`, or waiting again where that park came out short for the game not in front
        with time left of the quit's wait (`_ended`: `_quit_after`; the wait is QUIT_WAIT_S from the quit's taking,
        `_took_quit`), or waiting out the Lie Detector come in it (its alarm up as it ended: `_quit_after`'s `lie`); a
        hunt's wait on the Lie Detector, waited out so too, its words (`_said_wait_quit`) the reply only where it isn't
        (a hard stop, the agent's end). `run --restart`'s (Stop's `restart`) stops her hunt with no park of the agent's
        own (the session's stop asks none, its cancel left alone: a retreat it begins at its end goes on, agent.session.
        Stop.ask; nothing of the agent's own sent for the hunt after it; no wait for the game, `_quit_hunt`), the park
        wanted passed to the new agent (`_said_hunt_restart`); what moves her goes on to its end as for a quit; one
        whose new agent won't take her park over comes here a quit's (`_first_park`). A plain
        `ctl stop` that stops the park or the retreat run inside a `ctl stop --quit` (its park, her retreat from the Lie
        Detector come in its wait: `_stops_quits_own`) waits for the quit's reply (its tickets: the agent ends next;
        told so before it once the quit waits out a Lie Detector: `_with_quit`)."""
        state, session, running = self.state, self.session, self._cancel
        quit_ = getattr(ticket.cmd, "quit", False)
        restart = quit_ and getattr(ticket.cmd, "restart", False)
        if quit_:
            self._took_quit(restart)
        hunt_said = (self._said_hunt_restart if restart else self._said_hunt_quit if quit_ else
                     self._said_hunt_stopped)
        if state is State.HUNTING and session is not None:
            session.stop.ask(by, park=park and not restart, cancel=not restart)
            self._end_tickets.append((ticket, hunt_said))
            return True
        if state is State.PARKING and running is not None:
            if quit_:  # (her park goes on: how it came out, at its end)
                self._end_tickets.append((ticket, self._said_outcome))
                return False
            running.set()
            self._park_stopped = by
            if park:
                self._stood_down = by
            self._answered_at_end(ticket, self._said_park_stopped if park else self._said_park_left)
            return True
        if state is State.RETREATING and running is not None:  # (her retreat's plans are the player's to cut by its
            if session is not None:                          # window: none here)
                session.stop.ask(by, park=park and not restart, cancel=not restart)
            if quit_:  # (her retreat goes on, within her window: how it came out, at its end)
                self._end_tickets.append((ticket, self._said_retreat_quit))
                return False
            running.set()
            self._answered_at_end(ticket, lambda: self._withdrawing(self._said_retreat_stopped()))
            return False
        if session is not None and state is State.HALTED:  # (on the Lie Detector inside it: its wait ends it)
            session.stop.ask(by, park=park and not restart, cancel=not restart)
            self._end_tickets.append((ticket, self._said_wait_quit if quit_ else self._said_wait_stopped))
            return False
        if session is not None:  # (a hunt's, its HUNTING not said yet: as one)
            session.stop.ask(by, park=park and not restart, cancel=not restart)
            self._end_tickets.append((ticket, hunt_said))
            return True
        self._queue.append(ticket)
        return False

    def _quit_posted(self, ticket: Ticket) -> None:
        """(the lock held) A command posted while a `ctl stop --quit` waits or parks her for it (`_quitting`): a stop or
        a park waits with it, its reply the quit's (`_quit_answer`: the agent ends next; told so at once while the quit
        waits out a Lie Detector, `_with_quit`: the quit's own reply minutes on maybe, past its console's wait), but a
        plain stop of the park or retreat run inside it (`_stops_quits_own`: `_stop_posted`'s); a hunt refused at once
        (QUITTING by the rule her park goes by then, `_quitting_words`; RESTARTING). `run --restart`'s quit posted in
        it makes it the restart's (`restart`: no wait and no park of its own from then, the park it wants passed to the
        new agent; what moves her and a Lie Detector under way still over first), but not one parking her first, nor
        one posted in a quit's wait that parks her first (`_first_park`: a quit's, she parks first)."""
        wait = self._quitting
        if isinstance(ticket.cmd, Hunt):
            return ticket.answer(Reply(False, self._quitting_words(self._restarting, wait)))
        wait.tickets.append(ticket)
        if getattr(ticket.cmd, "restart", False) and getattr(ticket.cmd, "quit", False):
            wait.restart = self._restarting = True
        if wait.lie and not getattr(ticket.cmd, "quit", False):
            ticket.answer(self._with_quit(ticket.cmd, wait))

    def _first_park(self, ticket: Ticket) -> str | None:
        """(the lock held: `submit`, before the command is taken) `run --restart`'s quit (Stop's `restart`) whose new
        agent won't take over the park this agent would pass it (`_wont_take`: the owner's answer 2 of 2026-11-25), made
        a `ctl stop --quit` (its `restart` dropped, its `by`, RUN_RESTART, kept, why in its ticket's `wont`): she parks
        first by the quit's rule (the game brought to the front at once and her park, QUIT_WAIT_S at most; after a Lie
        Detector, its option B and the pass dialog's rule), then the agent ends, its words `run --restart`'s (`_first`,
        `_who`, `_said_as`). Fail closed where two restarts' new agents differ (both start one once the agent ends, and
        either may be the one that runs: the review of S1J-restart-park found the one taking her park over winning,
        before or after the other, the park passed on, nobody paged, and lab/agent.log saying she parks first): a
        restart under way whose new agent would take it over (`_restarting`, not answered yet) is taken as a quit with
        it (`_as_quit`), and one whose new agent would, posted while one is taken so (`_first`), joins it as a quit, its
        ticket's `wont` None, its reply saying another's new agent won't (`_quit_answer`). Its line for lab/agent.log,
        once taken; None: not such a quit (one the new agent takes over ends at once, as ever)."""
        cmd = ticket.cmd
        if not (isinstance(cmd, Stop) and cmd.quit and cmd.restart and not cmd.now and cmd.held is None):
            return None
        why = self._wont_take(cmd)
        if why is None and self._first is None:
            return None
        ticket.cmd, ticket.wont = dataclasses.replace(cmd, restart=False), why
        if why is None:  # (its new agent would take it over: another's won't, so she parks first all the same)
            return (f"its new agent would take her park over, but another `{RUN_RESTART}`'s won't ({self._first}): she "
                    f"parks first by `{CTL_STOP_QUIT}`'s rule, then the agent ends")
        if self._first is None:
            self._first = why
        under = self._as_quit()
        return (f"the new agent won't take her park over ({why}): she parks first by `{CTL_STOP_QUIT}`'s rule, then "
                "the agent ends" + (f" (the `{RUN_RESTART}` under way, whose new agent would, taken as a quit with it)"
                                    if under else ""))

    def _as_quit(self) -> bool:
        """(the lock held: `_first_park`, `_takes_over`) `run --restart`'s quit under way (`_restarting`: not answered
        yet), whose new agent would take her park over, made a `ctl stop --quit` from now on, parking her first (fail
        closed: another restart's new agent won't take it over, or its own won't now): no restart left in its wait
        (`_quitting`'s `restart`), its tickets a quit's (queued, waiting with it, or answered at an activity's end, her
        hunt's stop's in a quit's words then, `_said_hunt_quit`); her hunt's stop asked by it, with no park of the
        agent's own (agent.session.Stop.parks: no stop asked after it parks her), ends at her next look still
        (`_quit_hunt`), and she parks first once that hunt is over, from idle (`_first_after`, `_quit_after`). Whether
        one was under way."""
        if not self._restarting:
            return False
        self._restarting = False
        wait = self._quitting
        if wait is not None:
            wait.restart = False
        for ticket in [*self._queue, *(() if wait is None else wait.tickets)]:
            _quit_only(ticket)
        ends = []
        for ticket, said in self._end_tickets:
            _quit_only(ticket)
            ends.append((ticket, self._said_hunt_quit if said == self._said_hunt_restart else said))
        self._end_tickets = ends
        session = self.session if self.session is not None else self._hunting
        if session is not None and session.stop.asked() and not session.stop.parks:
            self._first_after = True
        return True

    def _takes_over(self, tickets) -> bool:
        """(the loop's, `run --restart`'s quit taken, `_on_quit`, or at the end of what it let run, `_quit_after`)
        Whether its new agent takes her park over still, by what its request told (`_wont_take`, read again now: the
        map she's on here may have moved since it was posted, a `ctl resume --map M` taken before it, say, or her hunt's
        map the agent's once that hunt was over, `_session_over`; the review of S1J-restart-park found the park passed
        on with the crash marker's map M, which the new agent dropped, the reply promising it, nobody paged); where it
        won't now, the restart is taken as a quit from here (`_as_quit`; `tickets`, taken off its queue or its
        activity's end, too: `_quit_only`), she parks first by the quit's rule, said. True with no restart among
        `tickets`. (Its wait's end once taken, `_restart_ends`, `_quit_lie_over`, reads it no more: nothing moves the
        map meanwhile, the loop taking no `ctl resume` and running no hunt while a quit waits.)"""
        why = None
        with self._lock:
            for ticket in tickets:
                cmd = ticket.cmd
                if isinstance(cmd, Stop) and cmd.restart and (why := self._wont_take(cmd)) is not None:
                    ticket.wont = why
                    break
            if why is None:
                return True
            if self._first is None:
                self._first = why
            self._as_quit()
            for ticket in tickets:
                _quit_only(ticket)
        self.log(f"agent: `{RUN_RESTART}`: the new agent won't take her park over now ({why}): she parks first by "
                 f"`{CTL_STOP_QUIT}`'s rule, then the agent ends")
        return False

    def _wont_take(self, cmd: Stop) -> str | None:
        """(the lock held: `_first_park`, `_takes_over`) Why `run --restart`'s new agent won't take over the park this
        agent would pass it, in words, by what the restart's request tells of it (Stop's `next_guard` and `next_map`:
        its `--guard`, `--map` and `--no-controller`, else lab/settings.toml as that agent will read it): its guard off
        or on alert only (nothing of its parks her: NEXT_OFF, NEXT_ALERT), or another map than the one she's on here
        (`_map_now`, the crash marker's, which its start's marker.carried drops the park for; none known here: no
        idle hunter, so none here or there parks her; her hunt's on a map other than this agent's between hunts with no
        stack built yet: its start cut short by the restart's stop, the map between hunts is the one the marker keeps,
        `_session_over`), or either not told (NEXT_UNTOLD: fail closed); None: it takes it."""
        mode, there, here = cmd.next_guard, cmd.next_map, self._map_now()
        if mode is None or not there:
            return NEXT_UNTOLD
        if mode != "on":
            return NEXT_OFF if mode == "off" else NEXT_ALERT
        if not here:
            return f"it will watch map {there}, and no map she's on is known here"
        if there != here:
            return f"it will watch map {there}, not map {here}, where she is"
        session = self.session
        if session is not None and session.hunter is None and here != self.map_id:
            return (f"her hunt on map {here} has no stack built yet: the map she's kept on as this agent ends isn't "
                    "known")
        return None

    def _who(self) -> str:
        """Who asked the quit under way, in words: `run --restart` (its own, or taken as a quit: `_first`), else `ctl
        stop --quit`."""
        return RUN_RESTART if self._restarting or self._first is not None else CTL_STOP_QUIT

    def _said_as(self, text: str) -> str:
        """`text`, a `ctl stop --quit`'s words, as said of the quit under way: `run --restart`'s where it's taken as a
        quit, parking her first (`_first`)."""
        if self._first is None or self._restarting:
            return text
        return text.replace(f"`{CTL_STOP_QUIT}`", f"`{RUN_RESTART}`")

    def _with_quit(self, cmd, wait: _QuitWait | None = None) -> Reply:
        """What a `ctl stop` or `ctl park` (`cmd`) waiting with the `ctl stop --quit` `wait` (None: beside one at an
        activity's end, her hunt's stop's, whose wait isn't made yet: `_end_tickets`) is told before the quit's end: at
        once while it waits out a Lie Detector (`_quit_posted`, `_quit_waits_out`), and past its own wait (`answer`):
        what the quit waits for and what comes of it (out the Lie Detector, QUIT_WAITS_OUT, `run --restart`'s
        RESTART_WAITS_OUT; else by the rule her park goes by then, `_quitting_words`: QUITTING, in its wait again after
        a Lie Detector QUITTING_AFTER, beside her hunt's stop QUITTING_HUNT; RESTARTING), and that it waits with it
        (WITH_QUIT), not ok (she isn't known to be parked, as "no answer ...: it stands" had it). It waits with it all
        the same: a try of the window fix's in the quit's wait ended for it, none after it (`command_waiting`). Told at
        once, this reply is its ticket's (Ticket.answer: the first one given), the quit's end answering it again to no
        effect; past its own wait it's `answer`'s return alone, the quit's end answering its ticket with the quit's own
        reply (the review of S1Z-minors found the words said otherwise). A restart taken as a quit, its words
        (`_said_as`)."""
        if wait is not None and wait.lie:
            head = f"the Lie Detector: {RESTART_WAITS_OUT if wait.restart else self._said_as(QUIT_WAITS_OUT)}"
        else:
            head = self._quitting_words(self._restarting if wait is None else wait.restart, wait)
        return Reply(False, f"{head}; `{CTL_PARK if isinstance(cmd, Park) else CTL_STOP}` {WITH_QUIT}")

    def _quitting_words(self, restart: bool, wait: _QuitWait | None = None) -> str:
        """(the lock held, a `ctl stop --quit` or `run --restart` taken and not answered: `_quit_at`) What a command it
        refuses (a hunt, a `ctl resume`), or a stop or a park waiting with it past its own wait (`_with_quit`), is told
        of it, by the rule her park goes by now: `restart`, `run --restart`'s (RESTARTING); its wait (`wait`,
        `_quitting`) again after a Lie Detector it waited out, the quiet rule whoever brought the game forward
        (QUITTING_AFTER, `after`: the owner's option B of 2026-11-24's second round); with no wait made, her hunt's
        stop's while a session runs, at its next look with the game in front (QUITTING_HUNT); else QUITTING; `run
        --restart`'s where it's taken as a quit, parking her first (`_said_as`). The review of S1J-quit-now found
        QUITTING's rule said in both. Its wait at a client size the pass dialog isn't looked at (`_quit_size`), its rule
        there (QUITTING_SIZE, `_size_rule`: QUIT_SIZE, or what holds her park there for good), as `ctl status` says it
        (the review of 994b93f8 found QUITTING's "the game brought to the front by the agent at once" said there,
        nothing brought forward). Waiting out a Lie Detector (`lie`), what it waits for, as a stop or a park waiting
        with it is told (QUIT_WAITS_OUT, `_with_quit`), with, at such a size as its wait read it last, that the agent's
        own look at the pass dialog doesn't come there (`idle_yours`: the review of 8b5753a1 found QUITTING_SIZE's
        "brought there, she parks" said in that wait, where no park comes till the client is set back)."""
        if restart:
            return RESTARTING
        if wait is not None and wait.lie:  # (waiting out a Lie Detector: what it waits for, as a stop or a park waiting
            size = self._quit_size          # with it is told, `_with_quit`; at a client size no look comes, so said)
            return (f"the agent is stopping: the Lie Detector: {self._said_as(QUIT_WAITS_OUT)}"
                    + ("" if size is None else f"; {idle_yours(size)}"))
        if wait is not None and self._quit_size is not None:
            return self._said_as(QUITTING_SIZE.format(rule=self._size_rule(self._quit_why, self._quit_size)[0]))
        if wait is not None:
            return self._said_as(QUITTING_AFTER if wait.after else QUITTING)
        return self._said_as(QUITTING_HUNT if self.session is not None else QUITTING)

    def _stops_quits_own(self, cmd) -> bool:
        """(the lock held, a `ctl stop --quit` waiting: `_quitting`) Whether `cmd` is a plain `ctl stop` posted while a
        park or a retreat of the loop's own runs inside it (its park, her retreat from the Lie Detector come in its
        wait: its cancel held), which it stops where she is at her next look, as it stops any (`_stop_posted`)."""
        return (isinstance(cmd, Stop) and not cmd.quit and self._cancel is not None
                and self.state in (State.PARKING, State.RETREATING))

    def _answered_at_end(self, ticket: Ticket, said: Callable[[], Reply]) -> None:
        """(the lock held) The ticket of a stop of a running park or retreat answered as it ends (`_end_tickets`, by
        `said`), or, run inside a `ctl stop --quit` (`_quitting`: its park, her retreat come in its wait), with the
        quit's reply (its tickets: `_quit_answer`, the agent's end next; told so before it once the quit waits out a
        Lie Detector, `_quit_waits_out`'s `_with_quit`)."""
        if self._quitting is not None:
            self._quitting.tickets.append(ticket)
        else:
            self._end_tickets.append((ticket, said))

    def _held_posted(self, ticket: Ticket, cmd: Stop) -> tuple[bool, str | None]:
        """A held stop (Stop's `held`: the command that asked the hunt so named and held it, `tour --loop`, ended by
        Ctrl+C, Ctrl+Break, its console's close, no reply in time; agent.ctl._stop_held): that hunt alone ended, and
        nothing of the agent's own sent for it, as nobody can tell whether whoever ended the command plays her (the
        owner's rule: where the agent can't tell, it sends nothing of its own). Running (its session's), it's ended as
        `ctl stop` ends one but with no park (`_stop_posted`, `park` False: StopAsked's `held`, no retreat, a park
        wanted, the guard's, which it makes only once nobody plays her, unless it's off or on alert only; its park at
        its end, or a stop's retreat, stopped where she is or never begun, the park left wanted; its stack still to be
        built, none built, and being built, its start cut short at its next step, plan or look: run_session). Its
        session over, what the agent does after it is that hunt's still (`_ended_held`, through `_session_over`): one
        running then, the urgent park after its failure, or her retreat from the Lie Detector come at its last park's
        end, is stopped where she is as `ctl stop` stops it but with no park (`_stop_posted`, `park` False: the guard
        not stood down, the park left wanted, its reply at its end), and none begins after it (`_to`: its cancel set as
        it's taken; `_failed`: no park, nor a page that says she's parking). The review of S1T-agent found that park
        run whole after `tour --loop`'s end, which a plain `ctl stop` stopped: the session over, nothing here was its
        hunt's. Not started yet (the loop's queue, or waiting for the game), it's withdrawn, nothing wanted for it (she
        wasn't moved for it). Its name is kept (`_ended_holds`), so the hunt it names never starts after it: one that
        reaches the agent later, its request on a connection of its own (the review of C29: the hunt came after the
        stop and hunted its 20 minutes, held by nothing), or taken off the queue by the loop as it came, is refused
        (HELD_GONE). Over already: nothing. Whether the plans are cut (`_stop_posted`'s), and what the log says of it
        (None: its session's end, or the activity it stops, says it)."""
        held, by = cmd.held, HELD_BY if cmd.by == CTL_STOP else cmd.by
        if held not in self._ended_holds:
            self._ended_holds.append(held)
        if self.session is not None and self._session_held == held:
            return self._stop_posted(ticket, by, park=False), None
        if held == self._ended_held:  # (its session over, what the agent does after it not yet)
            if self._cancel is not None and self.state in (State.PARKING, State.RETREATING):
                return self._stop_posted(ticket, by, park=False), None
            said = f"its hunt is over ({by}): nothing more of the agent's own begins for it"
            ticket.answer(Reply(True, said))
            return False, said
        queued = [t for t in self._queue if isinstance(t.cmd, Hunt) and t.cmd.held == held]
        for t in queued:
            self._queue.remove(t)
            t.answer(Reply(False, HELD_GONE))
        waits = self._queued_hunt is not None and self._queued_hunt.cmd.held == held
        if waits:
            self._put_back(self._queued_hunt)  # (the front's hold its queueing lifted back: it never starts)
            self._queued_hunt = None
        if queued or waits:
            said = (f"{WITHDRAWN if waits else 'the hunt asked for withdrawn before it started'} ({by}): nothing sent "
                    "for it, no park wanted for it")
        else:
            said = f"its hunt isn't running ({by}): over, or not come yet (it doesn't start if it comes)"
        ticket.answer(Reply(True, said))
        return False, said

    def _held_ended(self, cmd) -> bool:
        """(the lock held) Whether `cmd` is a held hunt whose stop has come (`_held_posted`): it never starts."""
        held = getattr(cmd, "held", None)
        return held is not None and held in self._ended_holds

    def _held_came(self) -> bool:
        """(from a hunt's session's end through what the agent does after it, `_session_over`) Whether that hunt was a
        held one whose stop has come (asked as it ran, or since its end: `_held_posted`): nothing more of the agent's
        own begins for it then (`_to`, `_failed`)."""
        with self._lock:
            return self._ended_held is not None and self._ended_held in self._ended_holds

    def _hunt_posted(self, ticket: Ticket) -> None:
        """`ctl hunt`: refused at once stopped by hand, with another asked for that hasn't started yet (ONE_HUNT: in the
        loop's queue, or waiting for the game), or with a hunt's session set: running, or parking or retreating at its
        end (SESSION_ENDING: its time up's park, a stop's retreat, a safety stop's among them, is its own, never
        cancelled for another hunt: decision 4; the review of C29 found one cancelled, and the hunt asked followed as
        the session that ended); parking for a park of the agent's own (her park's cancel held), her park cancelled (the
        hunt goes next: `_park_stopped`, CTL_HUNT); else the loop's. A held one whose stop came first (`_held_posted`)
        is refused before anything (HELD_GONE), and any once a `ctl stop --quit` or `run --restart` is taken
        (`_quit_at`: QUITTING, RESTARTING, the agent ends after it), whatever runs for it, a park or a retreat it lets
        run to its end among them, never cancelled for a hunt that can't start (the review of S1X-quit found a `ctl
        park`'s park cancelled so, the quit answered "not parked: cancelled" and not waiting for the game again)."""
        if self._quit_at is not None:
            return ticket.answer(Reply(False, self._quitting_words(self._restarting, self._quitting)))
        if self._held_ended(ticket.cmd):
            return ticket.answer(Reply(False, HELD_GONE))
        if self.state is State.HALTED and self.halt is Halt.STOPPED:
            return ticket.answer(Reply(False, BY_HAND))
        if self._queued_hunt is not None or any(isinstance(queued.cmd, Hunt) for queued in self._queue):
            return ticket.answer(Reply(False, ONE_HUNT))
        if self.session is not None and self.state is State.PARKING:
            return ticket.answer(Reply(False, f"{self._state_text()}: {SESSION_ENDING}"))
        if self.session is not None or self.state in (State.HUNTING, State.RETREATING):
            return ticket.answer(Reply(False, f"{self._state_text()}: `ctl stop` first"))
        if self.state is State.PARKING and self._cancel is not None:
            self._cancel.set()  # (her park ends at its next look: the hunt's now)
            self._park_stopped = CTL_HUNT
        self._queue.append(ticket)

    def _park_posted(self, ticket: Ticket) -> None:
        """`ctl park`: refused at once stopped by hand or with a hunt running (a hunt asked for while the game was
        away withdrawn all the same); parking already (its cancel held: `_stop_posted`), answered by that park; else
        the loop's."""
        if self.state is State.HALTED and self.halt is Halt.STOPPED:
            return ticket.answer(Reply(False, BY_HAND))
        if self.state is State.PARKING and self._cancel is not None:
            self._end_tickets.append((ticket, lambda: self._withdrawing(self._said_outcome("she was parking "
                                                                                         "already: "))))
            return
        if self.session is not None or self.state in (State.HUNTING, State.RETREATING):
            return ticket.answer(self._withdrawing(Reply(False, f"{self._state_text()}: `ctl stop` ends a hunt and "
                                                                "parks her")))
        self._queue.append(ticket)

    def _resume_posted(self, ticket: Ticket) -> None:
        """`ctl resume`: the loop's (`_on_resume`) only with a halt of the loop's own to take it out of (HALTED with no
        session running) or a hard stop asked and not handled yet (its halt's: a resume posted after it may lift it);
        else answered at once, nothing to resume (`_nothing_to_resume`: while she hunts, parks or retreats, idle or
        waiting, a session's wait on the Lie Detector), so it never waits in the queue for a halt that comes after it
        (the audit of S1: one asked while she hunted, "it stands" past its reply's time, lifted the error halt her
        hunt's failure came to later, and her care sent again with nobody having asked; `_start_hunt` answers one
        queued before a hunt it starts). While a `ctl stop --quit` or `run --restart` waits (`_quitting`: for the
        quiet and the game, or out the Lie Detector come in it, minutes maybe), no hard stop asked: answered at once,
        the agent ending after it (QUITTING by the rule her park goes by then, `_quitting_words`; RESTARTING), none
        taken from its queue meanwhile."""
        if self._quitting is not None and self._hard is None:
            ticket.answer(Reply(False, self._quitting_words(self._quitting.restart, self._quitting)))
            return
        if self._hard is not None or (self.state is State.HALTED and self.session is None):
            self._queue.append(ticket)
            return
        ticket.answer(self._nothing_to_resume(ticket.cmd.map_id))

    def _nothing_to_resume(self, map_id: int | None) -> Reply:
        """`ctl resume` with no halt to take the agent out of: nothing to resume, ok unless halted (a session's wait on
        the Lie Detector: it goes on by itself), `--map M` not taken (the map between hunts is the agent's: the one it
        took at its start, `run --map`'s, else gamelab.settings.map_source's, [hunt] map, else the last live hunt's,
        else the perception service's when its start map was named: `_start`, `_resolve_map`, owner question 56; then
        each hunt's that ran, `_session_over`, or a halt's `ctl resume --map M`, `_on_resume`)."""
        return Reply(map_id is None and self.state is not State.HALTED, f"nothing to resume ({self._state_text()})" + (
            "" if map_id is None else ": `--map` not taken (the map between hunts is the agent's, as `ctl status` "
                                      "says: the one it took at its start, then each hunt's that ran or a halt's "
                                      "`ctl resume --map`)"))

    def _cut(self, with_alarm: bool) -> None:
        """Every plan the player plays or is yet to take cut short (the ports' input: control.client.cut_running); not
        with the alarm up unless `with_alarm` (a hard stop's): then they're her retreat's, and the Lie Detector's cursor
        and OK (the rule `gamelab stop` had)."""
        try:
            if not with_alarm and self.ports.alarm.info() is not None:
                return
            self.ports.input.cut_running()
        except Exception as e:  # (said: the stop stands all the same)
            self.log(f"agent: the plans not cut ({type(e).__name__}: {e})")

    def _guard(self, mode: str | None) -> Reply:
        """`ctl guard [mode]`: [guard] mode written (gamelab.settings.save; the guard reads it at its next pass), or
        said."""
        if mode is None:
            return Reply(True, f"the guard is {self._guard_mode()}")
        try:
            features = settings_file.save({"guard": {"mode": mode}}, log=self.log)
        except settings_file.SettingsError as e:
            return Reply(False, f"the guard's mode not set: {e}")
        return Reply(True, f"the guard is {features.guard.mode} (lab/settings.toml [guard] mode)")

    def _said_outcome(self, head: str = "") -> Reply:
        """How her last retreat or park came out, as a reply: ok when she's there. A park or a stop's retreat the Lie
        Detector's alarm ended, hers from it made next (`_lie_detector_next`): how each came out, not ok (the alarm is
        up: the agent halts on it)."""
        out = self.last_outcome
        if out is None:
            return Reply(False, f"{head}not parked")
        made = [] if self.done is None else self.done.made
        if out.by == LIE_DETECTOR_BY and len(made) > 1:
            return Reply(False, f"{head}{made[-2][1].said()}; then her retreat from the Lie Detector: {out.said()}")
        return Reply(out.there, head + out.said())

    def _said_hunt_stopped(self, quit: bool = False) -> Reply:
        """A hunt's `ctl stop` answered at its end: how her park came out, and the park wanted if she isn't there (the
        guard's; once the game is back after a stop for later, the game away, that made no retreat: `_wanted`; a held
        stop's made none either, the park the guard's). `quit` (`ctl stop --quit`'s: `_said_hunt_quit`): no park
        promised, the guard ending with the agent (`_quit_answer` says what's left), a stop for later saying what her
        hunt's stop waited on, QUIT_WAIT_S from the quit's taking (`_stop_waited_on`: the game sent behind again each
        time the agent brought it to the front, its gate's why, or the desktop locked), and a hunt taken over saying so
        (TAKEN_NO_PARK, the takeover's words: FrontWatch.taken; the game sent behind again as the agent brings it to the
        front at once for the quit, the owner's answer 3 of 2026-11-25, may count its losses: "not parked" had said
        nothing of why), by how the session ended (`last_hunt`'s `over`, kept as it ends: no retreat and no park at its
        end, she's the person's), whatever her last outcome (the review of 11bc6e1f found her retreat from a Lie
        Detector earlier in that hunt, resumed after it, said instead, and "parked" where it had got her there)."""
        if quit and (taken := self._taken_words()) is not None:
            return Reply(False, f"not parked: {taken}")
        reply = self._said_outcome()
        if reply.ok or (self.wanted_park is None and not quit):
            return reply
        done = self.done
        later = (done is not None and done.retreat is None and isinstance(done.end, StopAsked)
                 and bool(getattr(done.end, "later", False)) and not getattr(done.end, "held", False))
        if quit:
            return Reply(False, reply.said + (f" ({self._stop_waited_on()})" if later else ""))
        return Reply(False, f"{reply.said}; {self._wanted('once the game is back' if later else '')}")

    def _stop_waited_on(self) -> str:
        """(a `ctl stop --quit`'s hunt's stop for later: QUIT_WAIT_S from the quit's taking of looks with nothing to act
        on, no retreat: `_quit_hunt`) What it waited on, in words, by what her hunt stood still for (`_stood_for`,
        `_hunt_waits`): the game not brought to the front (behind another window, minimized; not known), and why the
        agent didn't bring it there (`_quit_not_front`: its gate's why, Windows not bringing it, or the game sent
        behind again each time it did, SENT_BEHIND), else what bringing it there doesn't mend (the desktop locked, the
        client at another size, the game partly off the screen), as `_waiting_not_on_the_game` says it for idle and
        waiting. The review of 2a30a90b found the desktop locked all through (a quit from a remote shell, the game in
        front behind the lock) said as the game not brought to the front."""
        stood = self._stood_for
        if stood is None or stood in (GAME_AWAY["window"], GAME_AWAY["minimized"]):
            return self._quit_not_front()
        return stood

    def _said_hunt_quit(self) -> Reply:
        return self._said_hunt_stopped(quit=True)

    def _taken_words(self) -> str | None:
        """(a stop's reply at the end of the hunt it was asked of: `_said_hunt_stopped`'s quit's, `_said_wait_stopped`,
        `_said_wait_quit`) Where the hunt was taken over (`last_hunt`'s `over`, kept as it ends: Over.TAKEN_OVER, in a
        segment or in its resume's wait, whatever else the look that ended it read), TAKEN_NO_PARK with why
        (FrontWatch.taken): no retreat, no park and none wanted after it, she's the person's; None: it wasn't."""
        if (self.last_hunt or {}).get("over") != Over.TAKEN_OVER.value:
            return None
        taken = self.front.taken
        return TAKEN_NO_PARK + ("" if taken is None else f" ({taken})")

    def _said_hunt_restart(self) -> Reply:
        """`run --restart`'s stop of her hunt answered at its end (its tickets: `_quit_after`, then `_quit_answer`): how
        her retreat came out where one was made at its end (a safety stop's, her retreat from the Lie Detector: let run
        to their end), else no park of the agent's own (RESTARTS: the park wanted passes to the new agent), and at the
        wrong resolution its words after it, as between hunts (`_wrong_resolution`, `_restart_ends`: the review of
        87ef7301 found them left out there, the restart's words at once promising them)."""
        out = self.last_outcome
        if out is not None and out.retreat is not None:
            return self._said_outcome()
        wrong = self._wrong_resolution()
        return Reply(False, f"not parked: her hunt stopped: {RESTARTS}" + ("" if wrong is None else f"; {wrong}"))

    def _said_retreat_quit(self) -> Reply:
        """A `ctl stop --quit` asked as she retreated from the Lie Detector, its reply at her retreat's end where the
        quit isn't waited out at it (`_quit_after`: a hard stop, the agent's end; else answered at the Lie Detector's
        clear): how her retreat came out (her park none: nothing moves her with the alarm up)."""
        return self._said_outcome("her retreat from the Lie Detector: ")

    def _said_parked(self) -> Reply:
        """A `ctl stop`'s or a `ctl park`'s reply once her park from IDLE (or, `ctl park`'s, halted on an error) is
        over: how it came out, and the park it left wanted if she isn't there (`_wanted`: the guard's, or that nothing
        parks her), as a hunt's stop says it; not for a park cut short by hand or by a hunt asked (`_park_stopped`: the
        guard stood down, or the hunt next), nor by a hard stop or the agent's end, nor once a `ctl stop --quit` is
        taken (`_quit_at`: the agent ends after it, the guard with it, and its own reply says what's left): none is left
        for the guard then."""
        reply = self._said_outcome()
        if (reply.ok or self.wanted_park is None or self._park_stopped is not None or self._hard is not None
                or self._quit is not None or self._quit_at is not None):
            return reply
        return Reply(False, f"{reply.said}; {self._wanted('')}")

    def _wanted(self, when: str, next_start: bool = False, restart: bool = False) -> str:
        """A park wanted, in words, as a stop's or a park's reply says it: the guard's (`when`: once the game is back),
        or with the guard off or on alert only (lab/settings.toml's [guard] mode as the agent reads it now) that
        nothing parks her (on alert it pages and makes no moves: behavior.guard.Guard.act), as `gamelab stop` said it
        then (behavior.guard.later, gone with `nav --park`, its last caller): no park promised that the guard won't make
        (turned on, it makes it). `next_start` (a `ctl stop --quit`'s reply, the park kept for the agent's next start:
        `_quit_answer`): as that start wants it, on this game and map alone (marker.carried), its guard's by the mode
        that start reads (`_next_guard_mode`); `restart` too (`run --restart`'s: the new agent's, started next, which
        takes it over, its guard on as the restart's request told it: `_wont_take`, one that won't being a quit's,
        `_first_park`)."""
        mode = "on" if restart else self._next_guard_mode() if next_start else self._guard_mode()
        head = (f"{NEW_WANTS}, on this game and map" if restart else
                "its next start wants her parked, on this game and map" if next_start else "a park wanted")
        if mode == "off":
            return f"{head}, but the guard is off: nothing parks her then"
        if mode == "alert":
            return f"{head}, but the guard is on alert only: it pages, and nothing parks her then"
        return (f"{head}: its guard's" if next_start else f"{head}, the guard's") + (f" {when}" if when else "")

    def _withdraw(self) -> str:
        """A hunt asked for while the game was away (`_queued_hunt`) withdrawn, as a `ctl stop` or a `ctl park` since
        asks (none starts once the game is back), said in the log, the front's hold its queueing lifted put back
        (`_put_back`): its words for their reply ("" with none)."""
        with self._lock:
            queued, self._queued_hunt = self._queued_hunt, None
        if queued is None:
            return ""
        self.log(f"agent: {WITHDRAWN}")
        self._put_back(queued)
        return f"; {WITHDRAWN}"

    def _put_back(self, ticket: Ticket) -> None:
        """(a hunt queued in WAITING that lifted the front's hold after a takeover: `_on_hunt`) That hunt never started
        (withdrawn by a `ctl stop` or a `ctl park`, or a held one's stop; dropped at a halt; refused at its start): the
        hold back as if none had been asked (FrontWatch.hold: its pet not tended, the window fix trying nothing), said;
        nothing for any other ticket."""
        with self._lock:
            released = self._released
            if released is None or released[0] is not ticket:
                return
            self._released = None
        self.front.hold(released[1])
        self.log(f"agent: the hunt asked for didn't start: {FRONT_HELD}")

    def _withdrawing(self, reply: Reply) -> Reply:
        """`reply` (a stop's, a park's), a hunt asked for while the game was away withdrawn first (`_withdraw`), said
        in it."""
        said = self._withdraw()
        return dataclasses.replace(reply, said=reply.said + said) if said else reply

    def _said_park_stopped(self) -> Reply:
        return Reply(False, self._said_outcome("the park was stopped where she is: ").said)

    def _said_park_left(self) -> Reply:
        """A held stop's reply (`_held_posted`) once the park it stopped is over: stopped where she is, and the park
        left wanted for the guard (`_wanted`), if she isn't there."""
        reply = self._said_park_stopped()
        return reply if self.wanted_park is None else Reply(False, f"{reply.said}; {self._wanted('')}")

    def _said_retreat_stopped(self) -> Reply:
        return self._said_outcome("her retreat from the Lie Detector was stopped where she is: ")

    def _said_wait_stopped(self) -> Reply:
        """A `ctl stop` of a hunt waiting on the Lie Detector (HALTED inside its session), answered at its end: nothing
        moves her with its alarm up, or, cleared by then (the session's own settle, or its pass dialog's wait), what
        the agent says of the cycle its wait hands over (`_handed`, `_take_cycle`'s): its pass dialog's words while it
        isn't seen gone (`_dialog_words`: DIALOG_UP, DIALOG_LEFT, DIALOG_UNKNOWN; the agent HALTED on it till it is),
        else ALARM_CLEARED (as a `ctl stop` in its settle is told); one whose wait's last read had its alarm up, cleared
        as of now (the agent takes it so, read gone at its settle: `_settle`). It had said the alarm was up all the same
        (the review of S1S-care), and ALARM_CLEARED's "goes on, shortly" with the dialog up (the review of
        S1Z-ld-dialog's fixes: HALTED till it was closed). Taken over at the look that read it (`_taken_words`: the
        takeover's end whatever else that look reads, `_halted`), not ok, in the takeover's words, with the front's hold
        and its pass dialog not seen gone where so (TAKEN_DIALOG): the review of 43363950 found ALARM_CLEARED said, ok,
        of a hunt taken over, the park the stop asked dropped and the agent waiting on the dialog."""
        head = "the hunt is over (stopped while it waited on the Lie Detector)"
        if (taken := self._taken_words()) is not None:
            dialog = f"; {TAKEN_DIALOG}" if self._dialog_not_gone() is not None else ""
            return Reply(False, f"the hunt is over: {taken}, and {FRONT_HELD}{dialog}")
        if self.ports.alarm.info() is None:
            handed = self._handed
            cleared = None if handed is None else self.ports.clock.monotonic() if handed[2] is None else handed[2]
            dialog = None if cleared is None else self._dialog_words(cleared)
            return Reply(True, f"{head}; {dialog or ALARM_CLEARED}")
        return Reply(True, f"{head}: nothing moves her with its alarm up")

    def _said_wait_quit(self) -> Reply:
        """A `ctl stop --quit` of a hunt waiting on the Lie Detector (HALTED inside its session), its reply at its end
        where the quit isn't waited out at it (`_quit_after`: a hard stop, the agent's end; else answered at the Lie
        Detector's clear, the owner's answer 1 of 2026-11-24): her retreat from it there (no park wanted), parked,
        where, but only with nobody's keyboard or mouse input seen since its pass dialog was last seen up in that
        cycle, or, it not seen up, since its test's end (END_S before the session's clear, or now with its alarm up
        still: fail closed), as a quit waiting it out has it (`_quit_lie_over`, `_wait_unmoved_since`; the review of
        130aef25 found it answered parked from her retreat alone here, the person having closed the dialog and played
        her); with such input not parked, she may not be where her retreat left her (`_moved_since`, `_left`), and,
        for the agent's end (not a hard stop: none wanted after it, owner question 73), a park wanted after it, kept
        for the next start with its pass dialog not seen gone where so (`_park_unseen`); else not parked, nothing
        moving her with its alarm up, or, cleared by then, the agent ending before it goes on (ALARM_CLEARED_ENDING:
        the review of 2a30a90b found ALARM_CLEARED's "goes on, shortly" said of an agent that was ending); taken over
        at the look that read it, not parked in the takeover's words, no park wanted after it (`_taken_words`, as her
        hunt's stop's has it: the review of 43363950). (Its reply is made at the session's end whether or not the quit
        waits the Lie Detector out: what it sets is the agent's end's alone.)"""
        head = "the hunt is over (stopped while it waited on the Lie Detector)"
        if (taken := self._taken_words()) is not None:
            return Reply(False, f"not parked: {taken}")
        out = self.last_outcome
        if out is not None and out.there and self.wanted_park is None:
            if not self._someone_since(self._wait_unmoved_since()):
                return Reply(True, f"{head}; {_whose(out)}{out.said()}")
            self._moved_since = out
            if self._quit is not None and self._hard is None and client.stopped() is None:  # (the agent's end: kept
                self.wanted_park = WantedPark(AFTER_LIE_DETECTOR, False, self.ports.clock.time(),  # for its next start)
                                              LIE_DETECTOR_WANTED)
                self._park_unseen = self._park_unseen or self._dialog_not_gone() is not None
            return Reply(False, f"not parked: {head}")
        if self.ports.alarm.info() is None:
            return Reply(False, f"not parked: {head}; {ALARM_CLEARED_ENDING}")
        return Reply(False, f"not parked: {head}: nothing moves her with its alarm up")

    # --- the loop's ticks ---------------------------------------------------------------------------------------

    def _start(self) -> None:
        """The loop's start: the map it watches between hunts if it wasn't given one (`_resolve_map`), the crash marker
        of the agent before (a Lie Detector's pass dialog it ended with not seen gone, on the game's same process now,
        whatever the map it watched, its end clean or not, and whether a park is kept: every park of hers held till a
        look has the dialog not up, `park_unseen`, said, marker.unseen, `_park_unseen`; an urgent park wanted if it died
        hunting, parking or retreating: marker.left_behind; after its clean end the park it still wanted then, as it
        was, on the game's same process alone and on the map it watched: marker.carried, a game started again since
        having her at login or in town, another map maybe her on another; said with whose it is by the guard's mode,
        `_wanted`, held for that dialog where it's held, KEPT_WHEN, or why it's dropped), the features'
        `on_start(marker)`, the gc report started once (with
        telemetry), then HALTED on the Lie Detector if its alarm is up, else WAITING, said and marked (a hard stop the
        agent before was in ended with it: owner question 73's "while the agent runs"). An alarm up as it starts is the
        agent before's, which no key player clears now (one refuses to start with it up, and the Keeper holds it):
        halted on it till `clear-alarm` (ALARM_LEFT; its record kept, `_left_up`, for `ctl resume`'s words while that
        alarm is up, and HALTED's why halted on it again: `_left_alarm`, `_lie_why`), and a park wanted made only after
        that, said."""
        clock = self.ports.clock
        self._created, self._started = client.started(self._pid), clock.time()
        if not self.map_id:
            self._resolve_map()
        previous = marker.read() if self.previous is READ_AT_START else self.previous
        if marker.unseen(previous, self.game_process):  # (its pass dialog not seen gone as it ended: held for a look)
            self._park_unseen = True
            self.log(f"agent: {UNSEEN_START}")
        left = marker.left_behind(previous or {}, clock.time())  # (none: none left behind, the file not read again)
        if left is not None:
            self.wanted_park = left
            self.log(f"agent: {left.why}: an urgent park wanted, the guard's")
        else:
            kept, dropped = marker.carried(previous, self.game_process, self.map_id)
            if kept is not None:
                self.wanted_park = kept
                when = "once the game is in front" + (f" {KEPT_WHEN}" if self._park_unseen else "")
                self.log(f"agent: the park the agent before still wanted as it ended ({kept.why}): "
                         f"{self._wanted(when)}")
            elif dropped is not None:
                self.log(f"agent: the park the agent before still wanted as it ended isn't wanted now: {dropped}")
        self._hook("on_start", previous)
        if self.telemetry is not None:
            gcstats.report_every(telemetry.emit, when=telemetry.to_file)
        info = self.ports.alarm.info()
        if info is not None:
            self._cycle(info, None)
            self._left_up = info
            if self.wanted_park is not None:
                self.log(f"agent: the park wanted ({self.wanted_park.why}) is made only once the Lie Detector's alarm "
                         "is cleared (`python -m gamelab clear-alarm`)")
            self._to(State.HALTED, Halt.LIE_DETECTOR, why=ALARM_LEFT, force=True)
        else:
            self._to(State.WAITING, why="starting", force=True)

    def _resolve_map(self) -> None:
        """The map it watches between hunts as lab/settings.toml has it (gamelab.settings.map_source: [hunt] map, else
        the last live hunt's, else the perception service's), said with where it came from; none: no idle hunter, the
        guard blind (owner questions 62-63: no map to fall back on, hunts refused until one is named)."""
        try:
            self.map_id, where = settings_file.map_source((self.settings or settings_file.current)())
        except Exception as e:  # (said: no map then, as with none)
            self.map_id, where = None, f"not read ({type(e).__name__}: {e})"
        if self.map_id:
            self.log(f"agent: the map between hunts: {self.map_id}, {where}")
        else:
            self.map_id = None
            self.log(f"agent: no map between hunts ({where}): no idle hunter, so the guard is blind")

    def _drain(self) -> None:
        """Each feature's `drain()` (the VitalsTap's states into the one Vitals, the guard's look at her input: no input
        sent), at every tick whatever the state and at every look at the alarm while a session waits on it
        (run_session's `between`); one that fails is said once a kind, and stops nothing. A `ctl stop --quit`'s or `run
        --restart`'s watch on the keyboard and mouse told Windows' last input then too (`_watch_input`: halted on a Lie
        Detector among it, so someone's input before the agent's own click on its pass dialog is seen)."""
        self._watch_input()
        for feature in self.features:
            drain = getattr(feature, "drain", None)
            if drain is None:
                continue
            try:
                drain()
            except Exception as e:
                self._say_once(("drain", id(feature), type(e)), f"agent: a feature's drain failed "
                                                                 f"({type(e).__name__}: {e}); it goes on")

    def _tick(self) -> None:
        """One tick: the alarm read first (whatever else follows), then whether a key player is up (`_player_read`: her
        pet's hold on a pass dialog not known), the features drained, a hard stop asked halts it, a
        `ctl stop --quit` answered (`_quit_said`) has nothing more (the agent ends next), the state's own (halted: the
        alarm cleared, its Truth Booth; the alarm come: her retreat if she may, then halted; else the game window,
        WAITING or IDLE), then a `ctl stop --quit`'s wait (`_quit_tick`: for the game, or out the Lie Detector come in
        it) with nothing else meanwhile but the window fix's tick (`_quit_fix`), else one command; with neither an
        activity nor a command, IDLE or WAITING, the features' tick, then a park asked for (neither once a hard stop or
        the agent's end is asked, meanwhile too)."""
        self._ran = False
        info = self.ports.alarm.info()  # (first, at every tick)
        self._alarm_read(info)
        self._player_read()  # (no key player up, or one held: a Lie Detector would raise no alarm)
        self._drain()  # (it sends nothing: halted too)
        if self._hard is not None:
            return self._halt_stopped()
        if self._quit_said is not None:
            return
        if self.state is State.HALTED:
            self._halted_tick(info)
        elif info is not None:
            self._alarm_came(info)
        else:
            self._ready_tick()
        if self._quitting is not None:
            return self._quit_tick()
        if self._ran or self.stopping():
            return
        with self._lock:
            ticket = self._queue.popleft() if self._queue else None
        if ticket is not None:
            return self._command(ticket)
        if self.state in (State.IDLE, State.WAITING):  # (never with the alarm up: halted then; never halted)
            self._features_tick()
        if not self.stopping():  # (a hard stop asked while they ticked: the next tick halts, the park dropped)
            self._park_asked()

    def stopping(self) -> str | None:
        """Why nothing more is started or sent now, if a hard stop (by whom) or the agent's end (why: `shutdown`'s, or a
        `ctl stop --quit` answered, its end next) has been asked, from any thread, and not handled yet; None: neither.
        The care features ask it before each plan and each Alt+Enter of theirs (agent.care), as what they send may take
        seconds, and the process's gate before anything brings the game forward (`front_refused`: a read under way as
        the agent's end came, between hunts too)."""
        hard, quit_ = self._hard, self._quit or self._quit_said
        if hard is not None:
            return f"a hard stop ({hard})"
        return None if quit_ is None else f"the agent stopping ({quit_})"

    def _halted_tick(self, info: dict | None) -> None:
        """HALTED: on the Lie Detector with no session, the Truth Booth seen in its cycle (HALTED(TRUTH_BOOTH), paged),
        or its clear (`_cleared`); its pass dialog's look followed at every tick, its alarm up too (`_dialog_now`: when
        it was last seen up, `_dialog_up_at`, so an unmoved quit counts from that last sighting wherever it falls,
        `_unmoved_since`); the rest wait for a command (`ctl resume`)."""
        if self.halt is not Halt.LIE_DETECTOR:
            return
        self._dialog_now()
        if info is None:
            return self._cleared()
        if self._cleared_at is not None:  # (up again in its settle or its pass dialog's wait: the alarm's words again)
            self._to(State.HALTED, Halt.LIE_DETECTOR, why=self._lie_why(ALARM_UP))
        self._cycle_info, self._cleared_at, self._dialog_why = info, None, None
        if TRUTH_BOOTH in (info.get("forms") or ()):
            self._in_cycle = False  # (its own halt from here: `ctl resume --map M` once its alarm is cleared)
            self._to(State.HALTED, Halt.TRUTH_BOOTH, why="the Truth Booth: clear the alarm, then `ctl resume --map M`")
            self._page("MapleStory: Truth Booth", "Truth Booth: clear the alarm and confirm the map (`ctl resume`)",
                       True, "truth_booth")

    def _cleared(self) -> None:
        """The Lie Detector's alarm cleared with no session to resume: RESUME_SETTLE_S on, and not before a test never
        seen in the cycle may be over (`_unseen_until`, owner question 36), then not before its pass dialog is seen gone
        (`_dialog_holds`, the owner's answer 2 of 2026-11-24's second round: HALTED on it meanwhile, its words saying
        the dialog is still up and that nothing moves her till it's closed, DIALOG_UP, or not known, DIALOG_UNKNOWN,
        said once a change; no guard's pass, as in any halt; paged once if it's still up PASS_DIALOG_S after the clear,
        DIALOG_LEFT, the wait going on with nothing sent): the Lie Detector is over for her moves only then. No park of
        the agent's own (the person has just answered the test at the keyboard): a park wanted for the guard
        (AFTER_LIE_DETECTOR, by LIE_DETECTOR_WANTED) unless her retreat in that cycle got her there, or none after a
        session left unanswered (UNANSWERED_NO_PARK: she may not be where she was) or taken over (TAKEN_NO_PARK: she's
        the person's), said with that reason (`_no_park_after`); then IDLE or WAITING. Meanwhile its words say so
        (ALARM_CLEARED, then the dialog's: the status's, and what a hunt or a park asked for is told), not that the
        alarm is up. A `ctl stop --quit` (or `run --restart`) waiting it out is answered then, or waits again from then
        (`_quit_lie_over`: the owner's answers 1 of 2026-11-24, (b) of its third round and option B of its second), or,
        its dialog not seen gone PASS_DIALOG_S after the clear (or QUIT_WAIT_S after its taking where that's later:
        `_dialog_bound`), answered then, the dialog's words in its reply (its why, with the client's size where no look
        can come, `_kept_size`; the park wanted after it kept for the next start or passed to the new agent with its
        dialog not seen gone said, her retreat in it there with someone's input since the dialog's last sighting among
        it; with the parked reply, or the one with no park after the cycle, after them), and, parked or not, that dialog
        kept for the next start apart from any park, every park of hers held there for a look (`_park_unseen`). A quit
        with no park after the cycle (none wanted after it, a session left
        unanswered or taken over; or
        her retreat in it got her there) waits on the dialog all the same, as a restart does: the agent's end would lose
        the Violetta watcher's OK click with its perception service (the owner's answer 1 B of 2026-11-22; the audit of
        ded92acf found it answered at the settle's end, the dialog left up for the next start). Its dialog not known for
        the game behind or minimized (its frames unfit to look at), the agent brings the game to the front itself to
        look (`_quit_front`'s `look`: not a move of hers; a quit's at once, the owner's answer 3 of 2026-11-25; a
        restart's once nobody has used the keyboard or mouse for FRONT_QUIET_S, its own Lie Detector clicks aside, as
        before, that answer not reaching it; neither at a client size the dialog isn't looked at and the window fix
        won't set right, `_kept_size`, HALTED's why saying so, the audit of S1J; with none of those waiting on it, the
        agent's own look by the quiet rule,
        `_idle_front`: the owner's answer 1 of 2026-11-25, IDLE_LOOKS tries a clear at most, then paged and left to the
        person; run I's audit found the agent halted for as long as the game was behind, no guard's pass, no park after
        it, no pet food and no OK click of the watcher's, which needs the game in front; HALTED's why saying what that
        look does, re-worded once a change: `_lie_why`, `_idle_never`), the Lie Detector over
        for her moves once a look since has the dialog gone for DIALOG_GONE_S (the review of S1Z-ld-dialog found the
        quit and the restart held to that bound, the person gone back to the console); not known with the game in front,
        not minimized (another size: no look made there), the window fix ticks in it by its own rules and gate
        (`dialog_unseen`, `_quit_fix`: the owner's decision of 2026-11-19), quit or not. The cycle's over then
        (`_in_cycle`), not before: a hard stop's `ctl resume` in it comes back to it (`_settle`)."""
        clock = self.ports.clock
        now = clock.monotonic()
        if self._cleared_at is None:
            self._cleared_at = now
            self.log("agent: the Lie Detector's alarm cleared")
            self._to(State.HALTED, Halt.LIE_DETECTOR, why=self._lie_why(ALARM_CLEARED))
        unseen = _unseen_until(self._cycle_info, self._cycle_began)
        if now - self._cleared_at < RESUME_SETTLE_S or (unseen is not None and clock.time() < unseen):
            return
        # (a `ctl stop --quit` with no park after the cycle waits on the dialog too, as a restart's does: the agent's
        # end would lose the Violetta watcher's OK click with its perception service, the owner's answer 1 B of
        # 2026-11-22; the audit of ded92acf found it answered at the settle's end, the dialog left up for the next
        # start)
        held = self._dialog_holds(self._cleared_at, idle=self._quitting is None)
        if held is not None:
            if held != self._dialog_why:
                self._dialog_why = held
                self.log(f"agent: the Lie Detector isn't over for her moves yet: {held}")
                self._to(State.HALTED, Halt.LIE_DETECTOR, why=self._lie_why(held))
            elif (words := self._lie_why(held)) != self.why:  # (what the agent's own look does now: it can come, or
                # not, `_idle_never`; a quit's or a restart's, whether it comes at the client's size, known once a
                # minimized game is restored: `_kept_size`, the review of 994b93f8)
                self._to(State.HALTED, Halt.LIE_DETECTOR, why=words)
            if held == DIALOG_UNKNOWN and self._in_view():  # (in front, another size: the window fix, by its gate)
                self._quit_fix(DIALOG_WAIT)
                if self._hard is not None or self._alarm_up(fail=True):  # (come in its try: the next tick's, a quit
                    return                                                # never answered with it up)
            wait = self._quitting
            if wait is not None and wait.lie and self._out_of_view():  # (not known for the game behind: a look)
                self._quit_front(look=True)
            elif wait is None and held == DIALOG_UNKNOWN and self._out_of_view():  # (nothing else waits on it: the
                self._idle_front()  # agent's own look, by the quiet rule, IDLE_LOOKS tries a clear at most)
            if (wait is None or not wait.lie or now < self._dialog_bound()
                    or self._dialog_closing()):  # (its bound: but for a close whose settle is under way)
                return
        elif self._dialog_why is not None:
            self.log("agent: the Lie Detector's pass dialog seen gone: it's over for her moves")
        self._dialog_why = None
        out, wanted, no_park = self._cycle_outcome, self.wanted_park, self._no_park_after
        if no_park is not None:
            self.log(f"agent: no park wanted after it ({no_park})")
        elif (out is None or not out.there) and not (wanted is not None and wanted.urgent):  # (an urgent one stays)
            self.wanted_park = WantedPark(AFTER_LIE_DETECTOR, False, clock.time(), LIE_DETECTOR_WANTED)
            self.log("agent: no park of its own after the Lie Detector: a park wanted, the guard's (by hand or not)")
        self._no_park_after, self._cycle_outcome, self._cycle_info = None, None, None
        self._in_cycle = False
        if (wait := self._quitting) is not None and self._quit_lie_over(wait, out, no_park, held):
            return  # (answered: the agent ends next)
        self._ready_tick()

    def _dialog_bound(self) -> float:
        """(a `ctl stop --quit` or `run --restart` waiting out a Lie Detector, its clear's settle over, its pass dialog
        not seen gone: `_cleared`) When it ends that wait (the ports' monotonic): PASS_DIALOG_S from the clear (the
        Violetta watcher's last look at the dialog), or QUIT_WAIT_S from its taking (`_quit_at`) where that's later, so
        one taken late in the dialog's wait has its own QUIT_WAIT_S for it to be seen gone, the agent bringing the game
        to the front itself to look (`_quit_front`'s `look`: a quit's at once, a restart's by its rule on input), and
        for the person to close it: the
        review of S1Z-ld-dialog's fixes found one taken past the clear's bound answered at the next tick, not parked,
        nothing brought forward to look. At most max(PASS_DIALOG_S, QUIT_WAIT_S) from the later of the clear and its
        taking: QUIT_SAY_S and RESTART_SAY_S cover it."""
        quit_at = self._quit_at
        return max(self._cleared_at + PASS_DIALOG_S, float("-inf") if quit_at is None else quit_at + QUIT_WAIT_S)

    def _idle_front(self) -> None:
        """(HALTED on a Lie Detector's clear with nothing else waiting on it, no quit, restart or hunt's resume:
        `_cleared`, its settle over, its pass dialog not known for the game behind or minimized, DIALOG_UNKNOWN) The
        owner's answer 1 of 2026-11-25: "once nobody has used the keyboard or mouse for 10 s, the agent brings the game
        to the front itself to look, as the quit does. Then it carries on, and its own OK click lands if the dialog is
        still up". The game brought to the front by the agent itself to look at the dialog (LOOK_FRONT: not a move of
        hers), a minimized one restored (the ports' window `bring_forward`, as her hunt's looks restore it), through
        the gate (`front_refused`, asked here and again by window.bring_to_front, its quiet rule held all through it,
        `_looking`: Windows telling the foreground's changes, where it is known, nobody at the keyboard or mouse for
        FRONT_QUIET_S, a key player up; none after a hard stop, with a takeover's front held or once the agent's end
        is asked), never with the Lie Detector's alarm up or not read, nor with the desktop locked or that not known
        (`_lock_why`: its frames unfit there, a bring-forward mends nothing); when it came kept (`_fronted_at`: the
        dialog seen gone by looks since alone, `_dialog_holds`), said, and the wait goes on as ever: the dialog seen
        gone, the Lie Detector is over for her moves (the guard's park after it, her pet, the window fix, by their own
        rules); seen up, its close waited for, the Violetta watcher's late OK click landing with the game in front
        (within its AFTER_S after the alarm went). Bounded so it never keeps pulling the game over someone's work
        (`_idle_look`, a clear's own: a new clear has its own tries and words, the review of a4df5fc1 having found that
        untested): a try only with the game behind or minimized (sent there again, after one that came), FRONT_QUIET_S
        after the one before at the soonest (IDLE_AGAIN), IDLE_LOOKS tries at most, each counted whether Windows
        brought the game there or not (one it never lets come isn't tried for ever), none more that clear after the
        last: HALTED's why IDLE_SPENT for IDLE_LOOK from it on (`_idle_tried`, `_lie_why`: whatever the game's view
        since, in front at another size too; the review of a4df5fc1 found the look still promised with none left, the
        game left in front by the last), and the game behind or minimized again after them, said and paged once as they
        run out (IDLE_RAN_OUT; DIALOG_PAGE_SPENT, the clear's dialog page, `_dialog_paged`: none at PASS_DIALOG_S after
        it; none where that page went out after them, DIALOG_PAGE_TRIED, `_dialog_holds`), the wait the person's (the
        game brought to the front by them). Why no try is made now is said once a change, afresh after each try and at
        each clear; where it can't come in this halt at all (`_idle_never`: a takeover's front held, no word of the
        foreground's changes, no bring-forward, the keyboard's and mouse's use not told, the desktop locked till it's
        unlocked; or the client at a size the
        dialog isn't looked at and nothing of the agent's own sets right, the wrong resolution or another size with the
        fix off or given up, `_kept_size`, no try made there: the review of a4df5fc1 found each bring-forward over
        someone's window mending nothing at 1920x1080, and its fixes' review so at full screen with the fix off or given
        up), HALTED's why and the dialog's page say
        that and why in place of IDLE_LOOK, the wait the person's from the start (the review of 370c3621 found them
        promising the look all through such a halt). Run I's audit found the agent halted for as long as the game was
        behind after a Lie Detector answered with no quit, restart or hunt waiting on it: no guard's pass, no park after
        it, no pet food, and no OK click of the watcher's, which needs the game in front."""
        cleared, tries, last, paged = self._idle_look
        if cleared != self._cleared_at:  # (a new clear: its own tries, its words said afresh)
            cleared, tries, last, paged = self._cleared_at, 0, float("-inf"), False
            self._idle_look = (cleared, tries, last, paged)
            self._said = {key for key in self._said if key[:1] != ("idle front",)}
        if tries >= IDLE_LOOKS:  # (all made, the game behind or minimized again: none more this clear, the person's)
            if not paged:  # (HALTED's why IDLE_SPENT since the last, `_idle_tried`)
                self._idle_look = (cleared, tries, last, True)
                self.log(f"agent: the game not brought to the front to look at the Lie Detector's pass dialog any "
                         f"more: {IDLE_RAN_OUT} (paged)")
                self._dialog_paged = cleared
                self._page(DIALOG_TITLE, DIALOG_PAGE_SPENT, False, "guard")
            return
        w, now = self.ports.window, self.ports.clock.monotonic()
        forward = getattr(w, "bring_forward", None)
        why = "the window port can't bring it forward" if forward is None else self._lock_why() or self._kept_size()
        if why is None and now - last < FRONT_QUIET_S:
            why = IDLE_AGAIN
        tried = came = minimized = False
        if why is None:
            try:
                minimized = w.minimized() is True
            except Exception:
                minimized = False
            self._looking = True
            try:
                why = self.front_refused()
                if why is None and self._alarm_up(fail=True):
                    why = "the Lie Detector's alarm is up"
                if why is None:
                    tried = True
                    came = bool(forward())
            except Exception as e:
                came, why = False, f"Windows didn't bring it there ({type(e).__name__}: {e})"
            finally:
                self._looking = False
        if not tried:  # (nothing done: said once a change)
            if ("idle front", why) not in self._said:
                self._said.add(("idle front", why))
                self.log(f"agent: the game not brought to the front to look at the Lie Detector's pass dialog ({why})")
            return
        tries += 1
        self._idle_look = (cleared, tries, now, False)
        self._said = {key for key in self._said if key[:1] != ("idle front",)}  # (said again after it)
        if not came:
            why = why or "Windows didn't bring it there"
            self.log(f"agent: the game not brought to the front to look at the Lie Detector's pass dialog ({why}): "
                     f"try {tries} of {IDLE_LOOKS}")
        else:
            self._fronted_at, self._front_clear = self.ports.clock.monotonic(), False
            look = (LOOK_FRONT.replace("the game brought", "the game restored and brought", 1) if minimized else
                    LOOK_FRONT)
            self.log(f"agent: nobody has used the keyboard or mouse for {FRONT_QUIET_S:g} s: {look}: try {tries} of "
                     f"{IDLE_LOOKS}")
        if tries >= IDLE_LOOKS:  # (the last: none more this clear, said from now whatever the game's view)
            self._to(State.HALTED, Halt.LIE_DETECTOR, why=self._lie_why(DIALOG_UNKNOWN))

    def _idle_tried(self) -> bool:
        """(HALTED's why, `_lie_why`, and the dialog's page, `_dialog_holds`, after a Lie Detector with nothing else
        waiting on it) Whether the agent's own looks at its pass dialog (`_idle_front`) are all made for this clear
        (`_cleared_at`: IDLE_LOOKS, none more), whatever the game's view since: the review of a4df5fc1 found HALTED's
        why and the page at PASS_DIALOG_S promising the look with none left while the game stayed in front (at a size
        the dialog isn't looked at, or its look failing), their end said only once the game went behind again."""
        cleared, tries, _, _ = self._idle_look
        return cleared is not None and cleared == self._cleared_at and tries >= IDLE_LOOKS

    def _idle_never(self) -> str | None:
        """(HALTED on a Lie Detector's clear with nothing else waiting on it, its pass dialog not known: what HALTED's
        why adds, `_lie_why`, and the dialog's page, `_dialog_holds`) Why the agent's own look at the dialog
        (`_idle_front`) can't come in this halt, in words: what its gate refuses it for that nothing of the halt's own
        lifts, for as long as it lasts: the front held after a takeover (FrontWatch.held: lifted by the next `ctl hunt`
        the loop takes alone, which HALTED refuses, `_halt_refusal`), Windows telling nothing of the foreground's
        changes (FrontWatch.heard: its hook not set, said at the agent's start), the window port with no bring-forward,
        or whether the keyboard or mouse is in use not told (the desktop's input age: `_front_quiet`'s rule can't be
        met); the desktop locked, or that not known (`_lock_why`: none tried there, its frames unfit, and only the
        person unlocking it lifts that: the review of bfba7362 found IDLE_LOOK in `ctl status` and DIALOG_PAGE_IDLE
        paged to the phone all through a lock, nothing brought forward, the lock paged nowhere in that halt; unlocked,
        HALTED's why is worded again, `_cleared`, and the look may come); or the client at a size the dialog isn't
        looked at and nothing of the agent's own sets right (`_kept_size`: no try made there, a bring-forward mending
        nothing; the person sets the size right, or the fix's switch on); None: it may come (what else holds
        it passes by itself: someone's input, no key player up while one starts again, lab/STOP, the alarm, the last
        try under FRONT_QUIET_S ago). The review of
        370c3621 found IDLE_LOOK in `ctl status` and DIALOG_PAGE_IDLE paged all through such a halt, none ever made: the
        agent halted for as long as the game stayed behind, which run I's audit had raised, under words saying it's
        handled."""
        if (held := self.front.held) is not None:
            return f"{held}: {FRONT_HELD}"
        if not self.front.heard:
            return "Windows tells nothing of the foreground's changes"
        if getattr(self.ports.window, "bring_forward", None) is None:
            return "the window port can't bring it forward"
        if self._input_age() is None:
            return UNTOLD
        return self._lock_why() or self._kept_size()

    def _kept_size(self) -> str | None:
        """(a bring-forward of the agent's own that a look at a Lie Detector's pass dialog must follow: its own look
        with nothing else waiting on it, `_idle_front`, and its words, `_idle_never`; a `ctl stop --quit`'s or `run
        --restart`'s park or look, `_quit_front`, and their words, `_lie_why`, `_quit_lie_over`; a hunt's resume's look,
        `_resume_front`, and its words, `_halted`: the review of 8b5753a1; the hold of every park of hers on that dialog
        the agent before ended with not seen gone, `park_unseen`) Why bringing the game to the front mends nothing, in
        words: its client at
        a size the dialog isn't looked at (the perception service looks at the game's own 1366x768 alone, as the
        Violetta watcher does) and nothing of the agent's own sets right (a feature's `kept_size`,
        agent.care.WindowFeature's: read off the window alone, no capture; the wrong resolution, windowed at 1920x1080
        or at a size Alt+Enter twice came back to, window.wrong_resolution's words, or full screen or windowed at
        another size with the window fix given up or switched off, where else it sets it right by its own gate once the
        game is in front: a look useful there; with how the person sets it right at the game while the agent runs).
        The review of a4df5fc1 found each of a clear's tries bringing the
        game over the person's window at such a size, the look not known in view after it; the audit of S1J, a quit's,
        again and again, her park never coming. None: not so, not known (the game minimized with no size read yet, no
        game window), no such feature, or one that fails (said once: the bring-forward made as before)."""
        return self._feature_words("kept_size", "the game's client size not read for the Lie Detector's pass dialog")

    def _wrong_resolution(self) -> str | None:
        """(a `ctl stop --quit` or `run --restart`, its wait: `_quit_tick`, `_restart_ends`; IDLE with no map between
        hunts, its why: `_ready_tick`; a look of her hunt's with nothing to act on for the client's size: `_hunt_wrong`)
        The wrong resolution's words while the game's client is windowed at it (a feature's `resolution`,
        agent.care.WindowFeature's: control.window_size.wrong_resolution, at 1920x1080 or at another size than its
        native 1366x768 that Alt+Enter twice came back to, read off the window alone, a minimized game's last read of
        that same window): set in the game's options, nothing of the agent's own sets it right (the owner's answer of
        2026-12-01). None: not so (windowed at another size the window fix sets right among it), not known, no such
        feature, or one that fails (said once)."""
        return self._feature_words("resolution", "the game's resolution not read")

    def _feature_words(self, name: str, unread: str) -> str | None:
        """The first feature's words its `name` method gives (`_kept_size`, `_wrong_resolution`); None: none gives any,
        or one fails (said once, `unread` its words)."""
        for feature in self.features:
            ask = getattr(feature, name, None)
            if ask is None:
                continue
            try:
                words = ask()
            except Exception as e:
                self._say_once((name, type(e)), f"agent: {unread} ({type(e).__name__}: {e})")
                return None
            if isinstance(words, str):
                return words
        return None

    def _refit(self) -> None:
        """(IDLE or WAITING, each tick: `_ready_tick`, a `ctl stop --quit`'s wait among it) Her idle hunter dropped
        (`rebuild`) once its eyes are made for another size than the game's client now (a feature's `misfit`,
        agent.care.WindowFeature's, read off the window alone: full screen, or windowed at another size; the owner's
        answer of 2026-12-01 and the call stated with it (i), "drop her idle hunter when the client leaves 1366x768"),
        so her build fails at that size and the agent waits on it: the window fix sets it right by its own gate, in a
        quit's wait too (`_quit_fix`), then she's built, and the look at the Lie Detector's pass dialog and her park
        follow; at the wrong resolution, said and paged by it. The audit of S1J found the agent IDLE at full screen with
        her idle hunter built for 1366x768, the window fix never ticking, a quit bringing the game forward again and
        again and never parking her. Waiting on her failed idle build, the client looked at for a fit again (a feature's
        `fit_again`: it has her built at once, `build_soon`, so in this tick, before the guard's pass asks a park
        wanted, which her not built would block; so too back at her eyes' size before the window fix opened an episode:
        the review of 87ef7301). One that fails is said once."""
        if self.state not in (State.IDLE, State.WAITING):
            return
        if self.hunter is None:
            if self.idle_build_failed() is not None:
                self._feature_words("fit_again", "whether the game's client is fit again not read")
            return
        why = self._feature_words("misfit", "whether her idle hunter's eyes fit the game's client not read")
        if why is not None:
            self.rebuild(why)

    def _alarm_came(self, info: dict, parked: bool = False) -> None:
        """The Lie Detector's alarm come with no hunt running (IDLE or WAITING): her retreat within her window
        (RetreatActivity, through the one end handler) only with her idle hunter, the game in front and nobody playing
        her (`by_hand`), else none (said: she stays, nothing sent); then HALTED on it. `parked`: up at the end of a park
        that moved her (one of the agent's own, a session's last: [SUP]'s PARKING row; come up as it ended, past its own
        last look at it: one that came while it ran ended it and was followed at once, `_park`): her retreat with her
        idle hunter, whether the game is in front and whether someone plays her not asked here (she was being driven;
        retreat_to_safety asks the ports all the same). Neither once its record has a test seen in its cycle already
        (`_test_seen`, its forms: [SUP] 4.2's test on screen, nothing sent): every input stops as a test shows, so no
        retreat starts after it (her window's file says nothing of it)."""
        self._no_park_after = None
        self._cycle(info, None)
        if (test := _test_seen(info)) is not None:
            why_not = f"the {test} seen in its cycle already"
        elif parked:
            why_not = "no idle hunter to drive her with" if self.hunter is None else None
        else:
            why_not = self._why_no_retreat()
        if why_not is not None:
            self.log(f"agent: the Lie Detector, no hunt running: she stays where she is, nothing sent ({why_not})")
        else:
            if parked:
                self.log("agent: the Lie Detector's alarm came while she parked: her retreat from it")
            self._run(RetreatActivity(self.hunter), LIE_DETECTOR_BY)
            self._cycle_outcome = self.last_outcome
            if self._quit is not None:
                return
            if self._hard is not None:
                return self._halt_stopped()
        self._to(State.HALTED, Halt.LIE_DETECTOR, why=self._lie_why(ALARM_UP))

    def _why_no_retreat(self) -> str | None:
        """Why her retreat from the Lie Detector with no hunt running isn't made (None: it is): no idle hunter, someone
        playing her (`_played`: not known counts, fail closed) or the game not in front."""
        if self.hunter is None:
            return "no idle hunter to drive her with"
        if (played := self._played()) is not None:
            return played
        front = self.ports.window.in_front()
        if front is not True:
            return "the game isn't in front" if front is False else "whether the game is in front isn't known"
        return None

    def _played(self) -> str | None:
        """Whether someone plays her now, in words (None: nobody): `by_hand` not given, failing or answering None (not
        known: her input not looked at all along lately, the person's keys maybe hidden among the agent's own plans
        lately, or not told by Windows) counts as someone playing her (fail closed: nothing sent). Asked before her
        retreat of its own from the Lie Detector (`_why_no_retreat`); not before a `ctl stop --quit`'s park after one,
        which goes by its quiet rule, as its first (`_quit_tick`)."""
        if self.by_hand is None:
            return "whether someone's playing her isn't known"
        try:
            played = self.by_hand()
        except Exception as e:
            return f"whether someone's playing her isn't known ({type(e).__name__}: {e})"
        if played is None:
            return NOT_KNOWN
        return "someone's playing her" if played else None

    def _ready_tick(self) -> None:
        """WAITING or IDLE, by the game window (there, not minimized) and the desktop (not locked), her idle hunter
        built once they are (`_idle_hunter`); IDLE with no map to build it on, said (NO_MAP, with the wrong resolution's
        words while the client is so, `_wrong_resolution`: no hunt starts there, the review of f4c8b0b8 having found
        `ctl status` silent on it with no map); IDLE after a hunt taken
        over, the front held till `ctl hunt` (its words: FRONT_HELD); IDLE, a hunt asked for while the game wasn't there
        starts, asked (the snapshot's `hunt_asked`) until its session is known as running (`_start_hunt`: in the same
        hold of the lock) or it's refused (the front's hold its queueing lifted put back: `_put_back`): `ctl hunt
        --wait` never looks between the two; none once a `ctl stop --quit` or `run --restart` is posted (`_quit_at`),
        which withdraws it as the loop takes it (`_on_quit`: said in its reply; the review of dae952ff found one
        started as the game came back with a restart posted, its stop parking her, the old agent's own park). A park
        wanted on a game started again since is dropped first (`_drop_relaunched`), and her idle hunter whose eyes don't
        fit the client now (`_refit`: built again at the client's size, its build failing there)."""
        self._drop_relaunched()
        self._refit()
        why = self._why_waiting()
        if why is None and self.hunter is None:
            why = self._idle_hunter()
        state = State.IDLE if why is None else State.WAITING
        if why is None and self.hunter is None and self.build is not None and not self.map_id:
            why = NO_MAP  # (nothing to wait for: IDLE all the same, the status saying so, and the wrong resolution)
            if (wrong := self._wrong_resolution()) is not None:
                why = f"{NO_MAP}; {wrong}"
        if why is None and state is State.IDLE and (held := self.front.held) is not None:
            why = f"{held}: {FRONT_HELD}"  # (IDLE all the same: a hunt taken over, until `ctl hunt`)
        if (state, None, why) != (self.state, self.halt, self.why):
            with self._lock:
                self.command = None
            self._to(state, why=why)
        if self._recording != IDLE_RECORD:
            self._record(IDLE_RECORD)
        if state is State.IDLE:
            with self._lock:  # (none once a `ctl stop --quit` or `run --restart` is posted: its taking withdraws it)
                ticket = self._queued_hunt if self._quit_at is None else None
            if ticket is not None:
                try:
                    self._start_hunt(ticket)
                finally:  # (refused, or failed, before its session was known: asked no more, never tried again)
                    with self._lock:
                        refused = self._queued_hunt is ticket
                        if refused:
                            self._queued_hunt = None
                    if refused:
                        self._put_back(ticket)

    def _why_waiting(self) -> str | None:
        """Why the agent waits (None: the game is there to act on): no game window, the game minimized, the desktop
        locked, the Lie Detector's pass dialog seen up (`pass_dialog_up`: no move of hers starts while it is, nor is
        her idle hunter built; a `ctl stop` or `ctl park` leaves a park wanted, a `ctl hunt` waits, as for the game
        away, `_once_back`); a port that can't tell counts as not there (fail closed)."""
        w = self.ports.window
        present = w.present()
        if present is not True:
            return NO_WINDOW if present is False else "whether the game window is there isn't known"
        minimized = w.minimized()
        if minimized is not False:
            return "the game is minimized" if minimized else "whether the game is minimized isn't known"
        return self._desktop_check(hunting=False) or self.pass_dialog_up()

    def _once_back(self, game: str = "it's back") -> str:
        """When what the agent waits on (WAITING) is over, in words for a stop's, a park's and a hunt's reply: the pass
        dialog's close (DIALOG_LEFT), else the game's return (`game`)."""
        return "once it's closed" if self.why == DIALOG_LEFT else f"once {game}"

    def _desktop_check(self, hunting: bool) -> str | None:
        """Whether the desktop is locked, in words (None: it isn't): nothing of the game is seen there (the capture's
        duplication is lost on the secure desktop), so the agent waits; paged once a lock (a hunt's stands still, or
        the guard is blind)."""
        desktop = getattr(self.ports, "desktop", None)
        if desktop is None:
            return None
        try:
            locked = desktop.locked()
        except Exception:
            locked = None
        if locked is False:
            self._locked_told = False
            return None
        if locked is True and not self._locked_told:
            self._locked_told = True
            self._page("MapleStory: the desktop is locked",
                       "the desktop is locked: " + ("her hunt stands still" if hunting else "the guard can't see her")
                       + " until it's unlocked", False, "hunt_stop" if hunting else "guard")
        return LOCKED if locked else LOCK_UNKNOWN

    def _hunt_waits(self, problem) -> None:
        """(a session's hunter's Senses.waits: a look with nothing to act on, her hunt about to stand still in its
        segment) the desktop looked at, LOCK_LOOK_S apart: locked, paged once; the status "waiting for the game" (owner
        question 44) while the desktop is locked or the game is away (GAME_AWAY: a fault of the window's own; the
        client windowed at the wrong resolution in its own words, `_hunt_wrong`, and so the game behind or minimized
        where its window's last read was so: perception.framecheck says a minimized game before its size, and the
        agent's gate holds her looks' bring-back there, `front_refused`), till a look passes (`_hunt_saw`); which, kept
        (`_stood_for`: what a stop asked of her hunt waits on). Then a `ctl stop --quit`'s or `run --restart`'s stop of
        her hunt (`_quit_hunt`)."""
        now = self.ports.clock.monotonic()
        if now >= self._lock_look_at:
            self._lock_look_at = now + LOCK_LOOK_S
            if self._desktop_check(hunting=True) == LOCKED:
                self._stood_for = LOCKED
                self._standing(f"waiting for the game ({LOCKED})")
                return self._quit_hunt(problem)
        kind = getattr(problem, "kind", None)
        away = GAME_AWAY.get(kind)
        # (the client's size; and the game behind or minimized, perception.framecheck saying a minimized game before its
        # size: its window's last read, `_wrong_resolution`, so her looks don't bring it back for nothing, the gate's)
        wrong = self._hunt_wrong() if kind in ("size", "window", "minimized") else None
        if wrong is not None:
            away = wrong
        if away is not None:
            self._stood_for = away
            self._standing(f"waiting for the game ({away})")
        self._quit_hunt(problem, wrong=wrong is not None)

    def _hunt_wrong(self) -> str | None:
        """(`_hunt_waits`: a look of her hunt's with nothing to act on for the client's size, or for the game behind or
        minimized) The wrong resolution's words while the game's client is windowed at it (`_wrong_resolution`, read
        off the window alone, a minimized game's off that same window's last read: at 1920x1080, or at a size her
        hunt's own fix's try came back to, its fixer the agent's, control.window_size.FIXER), where her hunt stands
        still and nothing of the agent's own sets it right (the owner's answer of 2026-12-01: it's set in the game's
        options): said and paged as between hunts (a feature's `hunting`, agent.care.WindowFeature's: once a size,
        again once a look of hers has passed since, `_hunt_saw`), HUNTING's why and what a stop asked of her hunt waits
        on in its words, her looks' bring-back held (`_stood_wrong`: the agent's gate, `front_refused`, so a game
        minimized there isn't restored over the person's window, nor one behind brought forward; the audit of run K
        found it pulled forward 16 times in 9 minutes, the person minimizing it again each time), and her hunt's own
        window fix held at each such look (its hunter's Senses.window_fix, control.window_size.SizeFix:
        `restart_steady`, so its STEADY_S never runs out and no Alt+Enter of its tries goes, as none of the window
        fix's goes there between hunts; the fix itself makes none there either, control.window_size.SizeFix: this hold
        is its second line). The review of f4c8b0b8 found her hunt standing still there as at any other size, its
        fix's two tries made and nothing paged till the hunt ended. None: not so (full screen or windowed at another
        size, say: its fix goes on as for any other fault; the game behind or minimized with no such read)."""
        wrong = self._wrong_resolution()
        if wrong is None:
            return None
        senses = getattr(getattr(self._hunting, "hunter", None), "senses", None)
        hold = getattr(getattr(senses, "window_fix", None), "restart_steady", None)
        if hold is not None:
            hold()
        self._stood_wrong = True
        self._hook("hunting", wrong)
        return wrong

    def _quit_hunt(self, problem, wrong: bool = False) -> None:
        """(a look of her hunt's with nothing to act on: `_hunt_waits`, on the loop's thread) Her hunt's stop asked by a
        `ctl stop --quit` (`_quit_at`; the session's stop asked, her hunter stoppable and not retreating, as her own
        stop's wait goes: behavior.hunter.Hunter._stop_waiting): `run --restart`'s (`_restarting`) ends it at once with
        no retreat (StopAsked for later: no wait for the game, the park wanted passed to the new agent), and so does
        any whose session's stop asks no park of the agent's own (agent.session.Stop.parks: the restart's, taken as a
        quit since, `_as_quit`, she parking first once the hunt is over, `_quit_after`; a held stop's); a quit's at a
        look at the wrong resolution (`wrong`: `_hunt_wrong`, where no look of hers passes and nothing of the agent's
        own sets it right, so no park can come in its wait), so too at once, its words what it waited on (the owner's
        answer of 2026-12-01, as between hunts, `_quit_wrong`: the review of 87ef7301 found it answered 30 s on, its
        words at once promising it), a look of the game behind or minimized where the wrong resolution is known among
        it (`_hunt_waits`: a minimized game's off that same window's last read, perception.framecheck saying a
        minimized game before its size, and between hunts that quit restores nothing, `_quit_tick`; the review of
        a5cf61a7 found the game restored and brought over the console for it, "she parks" said, then answered not parked
        at its next look), and once QUIT_WAIT_S from its taking is over, so too (`_said_hunt_quit` says what it waited
        on: `_stop_waited_on`); till then, with the game behind or minimized, the agent brings it to the front itself at
        once, as soon as its gate lets it (`_quit_front`: the segment's rule but for its quiet, the owner's answer 3 of
        2026-11-25; Windows telling the foreground's changes, and that the game left the front, its loss counted first,
        `_front_quiet`; a key player up), and her stop parks her at her next look (the owner's answer (b) of
        2026-11-24's third round: "a quit during a hunt: the hunt's stop, then the same"). A restart taken as a quit
        (`_first_park`), as a quit."""
        session = self._hunting
        hunter = getattr(session, "hunter", None)
        if (self._quit_at is None or session is None or not session.stop.asked()
                or getattr(hunter, "retreating", False) or not getattr(hunter, "stoppable", False)):
            return
        if (self._restarting or not session.stop.parks  # (nothing of the agent's own for it: no wait for the game;
                or wrong                                 # nor at the wrong resolution, which nothing of its own mends)
                or self.ports.clock.monotonic() >= self._quit_at + QUIT_WAIT_S):
            raise StopAsked(later=True)
        if getattr(problem, "kind", None) in ("window", "minimized"):  # (at the wrong resolution known: `wrong`, above)
            self._quit_front()

    def _hunt_saw(self, scene) -> None:
        """(a session's hunter's Senses.listeners: a look that passed) her hunt standing still no more; after it stood
        still at the wrong resolution (`_hunt_wrong`), the client set right (a feature's `hunting_right`: a wrong
        resolution after it said and paged again)."""
        self._stood_for = None
        if self._stood_wrong:
            self._stood_wrong = False
            self._hook("hunting_right")
        if self.why is not None:
            self._standing(None)

    def _standing(self, why: str | None) -> None:
        """Why her hunt stands still in its segment now, in words (None: it doesn't): HUNTING's `why` (the status's,
        the snapshot's), said once a change; nothing outside a segment."""
        if self.state is State.HUNTING and why != self.why:
            self._to(State.HUNTING, why=why, activity=self.activity)

    def _idle_hunter(self) -> str | None:
        """Her idle hunter built on the agent's map (`build`), or why it isn't (tried again BUILD_AGAIN_S after a
        failure; a build that found the game away, GameAway, at the next tick that finds it there: it waits on the
        game, as `_why_waiting` does, with no back-off, the review of C28 having seen a game minimized as it was built
        and restored at once leave her unbuilt for 30 s); none to build (no `build`, no map) isn't a reason to wait:
        IDLE with none. A failed build isn't tried again while a `ctl stop` or `ctl park` waits for the loop (its
        queue, `_queued_command`; not one waiting with a `ctl stop --quit`, which the loop never takes) and the agent
        waits on that very failure (`idle_build_failed`: WAITING on it): one posted then, the window fix's try or its
        last Alt+Enter's settle among it, is taken first, in WAITING, the state it was posted in (a park wanted, the
        guard's), and the build comes at the next tick; built first, the command was taken IDLE and parked her at once,
        whoever was at the game (the review of U3: `build_soon` after a try that set the client right). From any other
        state the build goes first, as before: a resume's (HALTED) at once, a stop or a
        park posted with it taken once she's built (the review of S1U-agent: a failure she had been built since, its
        words never cleared, had kept the agent WAITING on them at a `ctl resume --map M`, no build on M tried and the
        park posted with it not made). One posted while the build runs is taken IDLE, as any posted as the agent goes
        IDLE. Built, no failure stands (`_build_why` None), and the agent's process is frozen for the garbage
        collector, once (`_freeze_idle`)."""
        if self.build is None or not self.map_id:
            return None
        now = self.ports.clock.monotonic()
        if now < self._build_at:
            return self._build_why
        if self.idle_build_failed() is not None:
            with self._lock:
                queued = self._queued_command()
            if queued is not None:
                return self._build_why
        try:
            hunter = self.build(self.map_id)
        except GameAway as e:  # (the game minimized as it was built: a wait, tried again once it's back)
            self._build_why = None
            self.log(f"agent: her idle hunter not built on map {self.map_id}: {e}; built once it's back")
            return str(e)
        except Exception as e:
            self._build_at = now + BUILD_AGAIN_S
            self._build_why = f"her idle hunter not built on map {self.map_id} ({type(e).__name__}: {e})"
            self.log(f"agent: {self._build_why}; tried again in {BUILD_AGAIN_S:g} s")
            return self._build_why
        self._build_why = None  # (built: no failure stands, whatever failed before)
        self._adopt(hunter, self.map_id)
        self.log(f"agent: her idle hunter built on map {self.map_id}")
        self._freeze_idle(hunter)
        return None

    def _freeze_idle(self, hunter) -> None:
        """(the agent's own process, `agent`) Everything its idle body holds (her idle hunter, the care features)
        left alone by the garbage collector from here on (gcstats.freeze), once: after her first idle hunter is built,
        its OCR's models' load waited for first (OCR_WAIT_S at most), said."""
        if not self.agent or self._frozen:
            return
        self._frozen = True
        warm = getattr(hunter, "ocr_warm", None)
        if warm is not None:
            warm.join(OCR_WAIT_S)
        frozen, took = gcstats.freeze()
        self.log(f"agent: {frozen:,} objects frozen for the garbage collector in {1000 * took:.0f} ms")

    def idle_build_failed(self) -> str | None:
        """Why her idle hunter isn't built, while that's what the agent waits on (WAITING, its last try failed:
        `_build_why`, tried again BUILD_AGAIN_S on); None: built, none wanted (no `build`, no map), or the agent waits
        on something else (the game window gone or minimized, the desktop locked: `_why_waiting`; a build that found the
        game minimized, GameAway, is a wait on the game, no failed build) or isn't waiting. The care features'
        (agent.care.WindowFeature: the client set to a size her eyes are calibrated for), and `_idle_hunter`'s (a `ctl
        stop` or `ctl park` posted meanwhile taken first, in WAITING)."""
        if (self.state is State.WAITING and self.hunter is None and self._build_why is not None
                and self.why == self._build_why):
            return self._build_why
        return None

    def build_soon(self, why: str) -> None:
        """Her idle hunter tried again at the next tick that finds the game there, not BUILD_AGAIN_S after its last
        failure: a care feature's, on the loop's thread, once what failed it is put right (agent.care.WindowFeature:
        the client set to a size her eyes are calibrated for); said. Nothing while one is built or none failed since
        one last built her (a build that found the game minimized is tried again once it's back anyway: GameAway)."""
        if self.hunter is not None or self._build_why is None:
            return
        self.log(f"agent: her idle hunter tried again at once: {why}")
        self._build_at = float("-inf")

    def command_waiting(self) -> str | None:
        """A `ctl stop` or `ctl park` posted and waiting for the loop (its queue, `_queued_command`), or waiting with a
        `ctl stop --quit` (its tickets but the quit's own: `_quit_posted`), in words; None: none. A care feature's
        Alt+Enter-twice try (agent.care.FixGate) ends at its next check for it, and none starts while it waits: from the
        queue, so the loop takes the command in the state the try ran in: the window fix's WAITING (a park wanted, the
        guard's), its failed idle build not tried again before (`_idle_hunter`: one posted after the try's last check,
        in its last Alt+Enter's settle, is taken so too); her pet's IDLE (she parks then, as `ctl stop` and `ctl park`
        have it there). With a quit, the window fix's try in its wait for the game (`_quit_fix`) so too, as between
        hunts, and none after it in that wait (one answered with the quit, or told so before it, `_with_quit`, never
        taken by the loop): the review of ce2e65da found its second Alt+Enter played after a stop asked. So too the
        running session's stop asked (a `ctl stop`, a quit's or a restart's, while the window fix ticks in its resume's
        wait on the Lie Detector's pass dialog, `_halted`: the session ends, no resume): the review of 126edf74 found
        its second Alt+Enter played 7 s after a plain `ctl stop`, the stop's reply waiting for it. A hunt or a `ctl
        resume` isn't one: a queued hunt is what the window fix's try makes possible. (A hard stop isn't queued:
        `stopping`.)"""
        with self._lock:
            queued = self._queued_command()
            session = self.session if self.session is not None else self._hunting
            if queued is None and session is not None and session.stop.asked():
                return f"the hunt's stop asked ({session.stop.by or CTL_STOP}): it ends, with no resume"
            wait = self._quitting
            if queued is not None or wait is None:
                return queued
            for ticket in wait.tickets:
                if isinstance(ticket.cmd, Park) or (isinstance(ticket.cmd, Stop) and not ticket.cmd.quit):
                    return (f"a `ctl {'stop' if isinstance(ticket.cmd, Stop) else 'park'}` waits with "
                            f"`{self._who()}`")
        return None

    def _queued_command(self) -> str | None:
        """(the lock held) A `ctl stop` or `ctl park` posted and waiting for the loop (its queue), in words; None: none
        (`command_waiting`; `_idle_hunter`'s alone: one waiting with a `ctl stop --quit` is never taken by the loop, so
        her failed build is tried again all through the quit's wait)."""
        for ticket in self._queue:
            if isinstance(ticket.cmd, (Stop, Park)):
                return f"a `ctl {'stop' if isinstance(ticket.cmd, Stop) else 'park'}` waits for the agent"
        return None

    def rebuild(self, why: str) -> None:
        """Her idle hunter dropped (IDLE or WAITING: `_refit`, on the loop's thread), built again at the next tick that
        finds the game there, at the client's size then: her eyes are made at the game's native 1366x768 alone
        (gamelab.__main__._eyes), so at any other size that build fails and the agent waits on it till the client is
        set right (agent.care.WindowFeature: by its fix, or by the person at the wrong resolution); said (`why`: a
        feature's `misfit`, agent.care.WindowFeature's, her eyes made for another size than the client's now)."""
        if self.hunter is None or self.state not in (State.IDLE, State.WAITING):
            return
        self.log(f"agent: her idle hunter to be built again: {why}")
        dropped, self.hunter, self.hunter_map = self.hunter, None, None
        self._build_at, self._build_why = float("-inf"), None
        self._let_go(dropped)

    def _adopt(self, hunter, map_id: int | None) -> None:
        """`hunter` her idle hunter now (built, or a session's after it: its monster memory warm), on `map_id`, with
        nothing of a hunt's: no hunt's stop is its own (`stoppable`, `stop_asked`, `stopping`: a session's held or
        hard stop would end a retreat of hers and refuse her eyes' whole frames, her pet's panels among them, for as
        long as she's the idle hunter: agent.session.Frames, its eyes' own given back), no window fix (the session's
        Alt+Enter twice on a client of another size, agent.build.hunter_for's for a command that hunts: no park of the
        agent's tries one, owner question 57, as `nav --park`'s hunter never did), and none of the hunt's [checks] off
        (Hunter.checks_on: every check on, as an idle hunter built has them; a hunt's key check off had her pet food's
        doubt between hunts mark no remembered binding, the review of S1V-settings); the features' (`_care`); the one
        it replaces let go of (`_let_go`)."""
        try:
            hunter.stoppable = False
            hunter.stop_asked = _never
            hunter.stopping = _not_stopping
        except AttributeError:
            pass
        checks_on = getattr(hunter, "checks_on", None)
        if checks_on is not None:  # (a hunt's [checks], its build's: agent.build._checks_off)
            checks_on()
        senses = getattr(hunter, "senses", None)
        eyes = getattr(senses, "eyes", None)
        if isinstance(getattr(eyes, "full_frames", None), Frames):
            eyes.full_frames = eyes.full_frames.own
        if senses is not None and getattr(senses, "window_fix", None) is not None:
            senses.window_fix = None
        replaced, self.hunter, self.hunter_map = self.hunter, hunter, map_id
        self._care(hunter)
        if replaced is not None and replaced is not hunter:
            self._let_go(replaced, hunter)

    def _let_go(self, hunter, kept=None) -> None:
        """A hunter the loop keeps no more (her idle one dropped, or replaced by a session's; a session's replaced at a
        resume, `_resume`): its perception service client closed (each hunter the agent builds has one of its own,
        which nothing else closes before the process ends: one left open takes every state the service sends for the
        agent's whole life), unless `kept` (the hunter in its place) reads the same one (a resume's: built afresh on
        it); one that won't close is said once and stops nothing."""
        feed = getattr(getattr(hunter, "senses", None), "feed", None)
        close = getattr(feed, "close", None)
        if close is None or feed is getattr(getattr(kept, "senses", None), "feed", None):
            return
        try:
            close()
        except Exception as e:
            self._say_once(("let go", type(e)), f"agent: a perception client let go of not closed "
                                                f"({type(e).__name__}: {e})")

    def _care(self, hunter) -> None:
        """A hunter the loop builds or takes (her idle one; a session's as each of its stacks is built, before its next
        segment): no Vitals of its own (Hunter.vitals: the features' one is fed every state, agent.care.VitalsTap), and
        each feature's `adopt(hunter)` (the one Vitals drained at its looks, the one PetCare its pet's:
        agent.care.share_pet)."""
        try:
            hunter.vitals = None
        except AttributeError:
            pass
        self._hook("adopt", hunter)

    def _features_tick(self) -> None:
        """Each feature's `tick(now)`; one that fails is said once a kind, and stops nothing. None ticks once a hard
        stop or the agent's end is asked, while the others tick too (its plans cut by then: nothing sent after it), and
        one asked while a feature sends stops that too: each of its plans and Alt+Enters asks `stopping` first."""
        now = self.ports.clock.monotonic()
        for feature in self.features:
            if self.stopping():
                return
            try:
                feature.tick(now)
            except Exception as e:
                self._say_once(("tick", id(feature), type(e)), f"agent: a feature's tick failed "
                                                               f"({type(e).__name__}: {e}); it goes on")

    def _hook(self, name: str, *args) -> None:
        """Each feature's hook `name` (on_start, hunt_began, on_stood_down, adopt, parked, hunting, hunting_right)
        where it has one; one that fails is said and stops nothing."""
        for feature in self.features:
            fn = getattr(feature, name, None)
            if fn is None:
                continue
            try:
                fn(*args)
            except Exception as e:
                self.log(f"agent: a feature's {name} failed ({type(e).__name__}: {e})")

    def _park_asked(self) -> None:
        """A park asked for (request_park) made now if the agent is IDLE; else none is made (WAITING: with no idle
        hunter built, the desktop locked), said, and how it came out told as for a park with no idle hunter: not
        parked, blocked by what the agent waits for, for whom asked (`_came_out`: last_outcome, a park still wanted,
        the guard's "She can't park" at once, where it was told nothing until its parks were spent, as `nav --park
        --tell` told a park it had nothing to drive her with). A park asked for that sent nothing (blocked, that way or
        IDLE) leaves the park wanted it was asked on as it was (a crash's still urgent, for whom it was), but for one
        stopped by hand (`_park_stopped`): a `ctl stop` landed as it began, or as its end waited for its pages, stood
        the guard down (`on_stood_down`: the park wanted dropped, none made again on what set it off), and a hunt asked
        for goes next. None made either into a Lie Detector's pass dialog the agent before ended with not seen
        gone, till a look since this agent's start has it not up (`park_unseen`: blocked so, as WAITING; the guard
        asks it before it asks one, so this is for one asked as that look's word changed: the review of 994b93f8)."""
        with self._lock:
            by, self._park_wanted = self._park_wanted, None
        if by is None:
            return
        wanted = self.wanted_park
        held = self.park_unseen() if self.state is State.IDLE else None
        if self.state is not State.IDLE or held is not None:
            said = self._state_text() if held is None else held
            self.log(f"agent: the park {by} asked for not made ({said})")
            self.done = Done()
            self._came_out(Outcome(False, None, f"blocked: {said}", 0.0), by)
            return self._keep_wanted(wanted)
        out = self._park_now(by)
        if (out is not None and out.retreat is None and out.outcome.startswith("blocked")
                and self._park_stopped is None):
            self._keep_wanted(wanted)
        self._go_on()

    def _keep_wanted(self, wanted: WantedPark | None) -> None:
        """(a park asked for that sent nothing) The park wanted it was asked on, if there was one, wanted as it was."""
        if wanted is not None:
            self.wanted_park = wanted

    # --- the loop's commands ------------------------------------------------------------------------------------

    def _command(self, ticket: Ticket) -> None:
        cmd = ticket.cmd
        if isinstance(cmd, Hunt):
            self._on_hunt(ticket)
        elif isinstance(cmd, Stop):
            self._on_stop(ticket)
        elif isinstance(cmd, Park):
            self._on_park(ticket)
        elif isinstance(cmd, Resume):
            self._on_resume(ticket)

    def _halt_refusal(self) -> str | None:
        """Why HALTED refuses a hunt or a park (None: an error's halt, which takes them); on the Lie Detector, once its
        alarm has cleared and the agent waits before it goes on (`_cleared`), that (ALARM_CLEARED), or, its settle
        over, its pass dialog not seen gone (`_dialog_why`: DIALOG_UP, DIALOG_LEFT, DIALOG_UNKNOWN)."""
        if self.state is not State.HALTED or self.halt is Halt.ERROR:
            return None
        cleared = self._dialog_why or ALARM_CLEARED
        return {Halt.STOPPED: BY_HAND, Halt.LIE_DETECTOR: ALARM_UP if self._cleared_at is None else cleared,
                Halt.TRUTH_BOOTH: "the Truth Booth: clear the alarm, then `ctl resume --map M`"}[self.halt]

    def _on_hunt(self, ticket: Ticket) -> None:
        """`ctl hunt`, the loop's: none withdrawn already (`_hunt_unanswered`: its asker told so); refused once `run
        --restart` is posted behind it (`_restarting`: RESTARTING, no hunt of the old agent's started, stopped by its
        own stop, nor queued: the review of dae952ff; so too behind one taken as a quit, `_first`, in its words, not a
        hunt started only to be stopped; a `ctl stop --quit` behind it stops the hunt as a stop asked before its
        session was known does, `_start_hunt`); refused halted
        (but on an error); WAITING, it starts once the game is back (said now, with the number its session gets
        then: no session runs while the agent waits, and none starts before it; waiting on her idle hunter's failed
        build, with what the person may do about it, `build_help`, a care feature's) unless a `ctl stop` or a `ctl
        park` withdraws it meanwhile (or a held one's stop: `_held_posted`), or the agent halts first (DROPPED); else it
        starts now (`_start_hunt`: refused with the Lie Detector's alarm up, as from IDLE). A held one whose stop came
        as the loop took it is refused (HELD_GONE). Queued, it lifts the front's hold after a takeover (said), so the
        window fix may set the client right for it (agent.care.FixGate), put back if it never starts (`_put_back`)."""
        if ticket.withdrawn:
            return
        if self._restarting or self._first is not None:  # (`run --restart` posted behind it, a quit or not: no hunt
            # of the old agent's starts nor is queued)
            return ticket.answer(Reply(False, self._quitting_words(self._restarting, self._quitting)))
        if (refused := self._halt_refusal()) is not None:
            return ticket.answer(Reply(False, refused))
        if self.state is State.WAITING:
            held = None
            with self._lock:  # (queued and told in one: a withdrawal past its reply's time is wholly before or after)
                if ticket.withdrawn:
                    return
                if self._held_ended(ticket.cmd):
                    return ticket.answer(Reply(False, HELD_GONE))
                self._queued_hunt = queued = Ticket(ticket.cmd)
                if (held := self.front.release()) is not None:  # (a hunt asked for: the hold lifted while it's queued)
                    self._released = (queued, held)
                helps = self.build_help if self.build_help and self.why == self._build_why else None
                ticket.answer(Reply(True, f"the hunt starts {self._once_back('the game is back')} ({self.why})"
                                    + ("" if helps is None else f": {helps}"), hunt=self.hunts + 1))
            if held is not None:
                self.log(f"agent: a hunt asked for: the game may be brought to the front again (it wasn't since "
                         f"{held})")
            return
        self._start_hunt(ticket)

    def _on_stop(self, ticket: Ticket) -> None:
        """`ctl stop` with no hunt or activity running: IDLE, she parks now (the park it leaves wanted said:
        `_said_parked`), but not into a Lie Detector's pass dialog the agent before ended with not seen gone, till
        a look since this agent's start has it not up (`park_unseen`: nothing sent, said, a park wanted, the guard's
        then, unless one is already; the review of 994b93f8 found it made into it); WAITING, a park wanted once the game
        is back; halted, nothing moves her (said); a hunt asked for while the game was away withdrawn (`_withdrawing`).
        A quitting one (`ctl stop --quit`): `_on_quit`."""
        by, clock = ticket.cmd.by, self.ports.clock
        if getattr(ticket.cmd, "quit", False):
            return self._on_quit(ticket)
        if self.state is State.IDLE and (held := self.park_unseen()) is not None:
            if self.wanted_park is None:
                self.wanted_park = WantedPark(f"`{by}` with no hunt running ({held})", False, clock.time(), by)
            wanted = self._wanted(KEPT_ONCE)
            self.log(f"agent: `{by}`: no park now: {held}")
            return ticket.answer(self._withdrawing(Reply(True, f"no hunt is running; {held}: nothing sent; {wanted}")))
        if self.state is State.IDLE:
            self._park_now(by)
            ticket.answer(self._said_parked())
            return self._go_on()
        if self.state is State.WAITING:
            self.wanted_park = WantedPark(f"`{by}` with no hunt running ({self.why})", False, clock.time(), by)
            wanted = self._wanted(self._once_back())
            return ticket.answer(self._withdrawing(Reply(True, f"no hunt is running; {self.why}: {wanted}")))
        ticket.answer(self._withdrawing(Reply(True, self._halted_said())))

    def _halted_said(self, ending: bool = False) -> str:
        """(HALTED with no hunt running) Why nothing moves her, as a `ctl stop` is told; `ending` (a `ctl stop
        --quit`'s: `_halted_quit`, never halted on the Lie Detector, which a quit waits out), in words for an agent
        that's ending: no `ctl resume` advice (the review of 2a30a90b)."""
        if self.halt is Halt.LIE_DETECTOR and self._cleared_at is not None:
            return f"no hunt is running; {self._dialog_why or ALARM_CLEARED}"
        return {Halt.LIE_DETECTOR: "no hunt is running, and with the Lie Detector alarm up nothing moves her",
                Halt.TRUTH_BOOTH: "halted on the Truth Booth: nothing moves her",
                Halt.ERROR: "halted on an error: nothing moves her" + ("" if ending else " (`ctl resume` first)"),
                Halt.STOPPED: "stopped already by a hard stop: nothing is sent" if ending else
                "stopped already: nothing is sent until `ctl resume`"}.get(self.halt, self._state_text())

    # --- `ctl stop --quit`: she parks, then the agent ends (the owner's answer 2 of 2026-11-22) ----------------------

    def _on_quit(self, ticket: Ticket) -> None:
        """`ctl stop --quit` taken by the loop with no hunt or activity running (`run --restart`'s too, Stop's
        `restart`): a hunt asked for while the game was away withdrawn first (said in its reply); halted on the Truth
        Booth or by a hard stop, no park (`_quit_answer`: as `_halted_quit` has it); else its wait (`_quitting`: a stop
        or park queued behind it waits with it, a hunt refused, as from then on: `_quit_posted`); IDLE or WAITING with
        the guard knowing she's parked (`_known_parked`: the owner's answer 1 of 2026-11-24's second round), answered
        at once, parked where her last park left her, with no park of its own, none wanted or kept and nobody paged
        (`_quit_known`); else at once its first look (`_quit_tick`): halted on the Lie Detector, its alarm up or its
        clear's settle under way, it waits it out (`_quit_waits_out`: the owner's answer 1 of 2026-11-24); `run
        --restart`'s, else, ends the agent at once with no park of its own, the park it wants passed to the new agent
        (`_restart_ends`: the owner's answer (a) of 2026-11-24's third round), but one whose new agent won't take her
        park over, a quit from its posting on (`_first_park`: the owner's answer 2 of 2026-11-25), or from its taking,
        where it won't by then (`_takes_over`: the map she's on moved since it was posted), its words `run
        --restart`'s (`_who`); a quit halted on an error takes her out
        of it as `ctl park` takes her out of it (`_quit_halted`: the minor of run G's audit), then as from there; with
        the game behind or minimized (the console it's typed in in front, say), the agent brings it to the front itself
        at once, a minimized one restored (the owner's answer 3 of 2026-11-25: `_quit_front`, through its gate with no
        quiet rule), said in the log, and she parks at once, at the next tick, a look at the pass dialog since having
        it not up, while nobody has used the keyboard or mouse since (`_brought`: else, or with that bring-forward not
        taken for its own, by the quiet rule); at the wrong resolution (the client windowed at 1920x1080, or at another
        size than the game's native 1366x768 that Alt+Enter twice came back to: `_wrong_resolution`, the owner's answer
        of 2026-12-01), answered at once, not parked, its words the why, the park kept (`_quit_wrong`); not at a client
        size the pass dialog isn't looked at and the window fix won't set right, where no look follows it
        (`_kept_size`, QUIT_SIZE: full screen or windowed at another size with it off or given up; set back and brought
        to the front by the person, she parks by the quiet rule; the audit of S1J), unless her
        park waits on a look there all
        the same (`_park_held`, said so: after the agent's own bring-forward, a minimized game whose size it didn't know
        restored once, or the agent before having ended with that dialog not seen gone; the review of 994b93f8); every
        park of hers held on such a dialog till a look since the agent's start has it not up (`park_unseen`);
        with her idle hunter, the game in front already and nobody at the keyboard or mouse for
        FRONT_QUIET_S, she parks now; no park to be made, none; else it waits up to QUIT_WAIT_S from its posting
        (`_quit_at`), with the game in front already for FRONT_QUIET_S with nobody at the keyboard or mouse (the
        owner's answer (b) of 2026-11-24's third round, kept where the owner's answer 3 doesn't reach: someone may be
        playing at it), with it behind for its gate to let it come forward, said in the log (and by the command at
        once: agent.ctl.QUIT_ASKED), a park wanted meanwhile unless one is already; WAITING on what the game in front
        doesn't mend (`_waiting_not_on_the_game`: her idle hunter's failed build, tried again meanwhile, the window fix
        setting a wrong size right, `_quit_fix`; the desktop locked), she parks once that's over too, as said."""
        more = self._withdraw()  # (before her park: none starts at its end)
        if getattr(ticket.cmd, "restart", False):  # (its new agent's taking her park over read again: `_takes_over`)
            self._takes_over([ticket])
        restart = bool(getattr(ticket.cmd, "restart", False))
        with self._lock:  # (being taken from here till its wait is made or it's answered: a hard stop meanwhile, posted
            self._taking_quit = True  # on another thread, drops none of it, `_quit_dropped`; the review of 130aef25)
            self._took_quit(restart)  # (taken as it was posted: `_stop_posted`)
        try:
            since = self._quit_since  # (how she came out before it: one made since is its, `_left`)
            if self.state is State.HALTED and self.halt not in (Halt.LIE_DETECTOR, Halt.ERROR):
                return self._quit_answer([ticket], self._halted_quit(), more, since)
            with self._lock:  # (what's queued behind it as it would be posted from now: `_quit_posted`)
                queued, self._queue = self._queue, deque()
                self._quitting = wait = _QuitWait([ticket], self._quit_at + QUIT_WAIT_S, more, since=since,
                                                  restart=restart)
                self._taking_quit = False
                for t in queued:
                    if isinstance(t.cmd, (Stop, Park, Hunt)):
                        self._quit_posted(t)
                    else:
                        self._queue.append(t)
        finally:
            self._taking_quit = False
        if (known := self._known_parked()) is not None:
            return self._quit_known(wait, known)
        fronted = self._fronted_at
        self._quit_tick()
        if (self._quitting is None or wait.restart or wait.lie or self.last_outcome is not since
                or self.state is State.HALTED):
            return  # (answered, a park made and said: its own; or the Lie Detector waited out, said next)
        brought = self._fronted_at != fronted  # (its first tick brought the game forward itself: said so, she parks
        front = brought or self._in_view()  # next; the review of S1Z-quit-now found "in use" said after it)
        # (her park held on the pass dialog whatever is done in its wait but setting the client right: `_for_good`;
        # the review of 994b93f8 found "the keyboard or mouse in use" and the quiet rule said there)
        held = self._quit_why if _for_good(self._quit_why) else None
        why = (FRONTED if brought else
               self.why if self.state is State.WAITING and self.why else held if held is not None else
               "the game isn't in front" if not front else "the keyboard or mouse in use")
        if self.wanted_park is None:  # (one wanted already, a crash's or a Lie Detector's, kept as it is)
            self.wanted_park = WantedPark(f"`{self._who()}` with no hunt running ({why})", False,
                                          self.ports.clock.time(), ticket.cmd.by)
        if brought:
            return
        # (in front already: the quiet rule; behind, its gate refusing it now: the game brought forward once it lets it;
        # at a client size the pass dialog isn't looked at, none of the agent's own: the person's, then the quiet rule;
        # held there for good, once that's put right)
        parks = ("she parks only once that's put right" if held is not None else QUIT_QUIET if front else
                 QUIT_SIZE.format(size=self._quit_size) if self._quit_size is not None else
                 "the agent brings the game to the front itself and parks her as soon as its gate lets it")
        if self._waiting_not_on_the_game() is not None:
            parks = (parks.replace("she parks once ", "she parks once that's over and ", 1) if front else
                     f"once that's over, {parks}")
        self.log(f"agent: `{self._who()}`: {why}: {parks}, within {QUIT_WAIT_S:g} s, then the agent ends")

    def _known_parked(self) -> Outcome | None:
        """(a `ctl stop --quit` taken: `_on_quit`) Her last outcome when the guard knows she's parked (a feature's
        `known_parked`: agent.care.GuardFeature's rule, failing closed), with the agent IDLE or WAITING and nothing
        running, no park wanted, no hard stop asked nor its gate shut, and the Lie Detector's alarm down and read (its
        rules come first: one up is waited out, as ever; one not read, she isn't known parked and the quit works as
        before, fail closed: the review of S1Z-parked-quit found it said waited out); None otherwise: halted (no pass of
        the guard's is made then, so it doesn't know; an error's halt among it: the quit takes her out of it as `ctl
        park` does, and she parks), no such feature, or one that fails (said once)."""
        if (self.state not in (State.IDLE, State.WAITING) or self.wanted_park is not None or self._hard is not None
                or client.stopped() is not None or self._alarm_up(fail=True)):
            return None
        for feature in self.features:
            known = getattr(feature, "known_parked", None)
            if known is None:
                continue
            try:
                out = known()
            except Exception as e:
                self._say_once(("known parked", type(e)), f"agent: whether she's known parked not told "
                                                          f"({type(e).__name__}: {e}): she isn't")
                return None
            if out is not None and out is self.last_outcome:
                return out
        return None

    def _quit_known(self, wait: _QuitWait, out: Outcome) -> None:
        """(a `ctl stop --quit` or `run --restart` taken with the guard knowing she's parked: `_known_parked`) No park
        of its own, said in lab/agent.log with why; answered at once (`_quit_over`), each that waits with it too: parked
        where her last park left her (KNOWN_PARKED, the place as `out`, her last outcome, has it), ok, no park wanted so
        none kept for the agent's next start (none passed to `run --restart`'s new agent), nobody paged; then the
        agent's end, as after any."""
        place = out.place
        where = f"on {place.text()} ({place.why})" if place is not None else out.said()
        self.log(f"agent: `{self._who()}`: no park of its own: the guard knows "
                 f"she's parked ({out.said()}, for {out.by}; {NOBODY_SINCE}): the agent ends")
        self._quit_over(wait, Reply(True, f"{KNOWN_PARKED}, {where}, {NOBODY_SINCE}"))

    def _quit_tick(self) -> None:
        """(each tick while a `ctl stop --quit` waits: `_quitting`, nothing else of the loop's taken or ticked
        meanwhile, but for the window fix, `_quit_fix`) Halted: the Lie Detector waited out, an error's halt lifted once
        (`_quit_halted`). A Lie Detector to wait out with the agent not halted on it (`lie`: its alarm gone between the
        read that had the quit wait it out and the agent's settle after it): as at a clear of the agent's own
        (`_lie_gone`). `run --restart`'s: the agent's end at once, no park of its own (`_restart_ends`; one whose new
        agent won't take her park over is a quit's, `_first_park`). The game at the wrong resolution
        (`_wrong_resolution`: windowed at 1920x1080, or at a size Alt+Enter twice came back to): answered at once, not
        parked, in its
        words (`_quit_wrong`: the owner's answer of 2026-12-01), but not with the Lie Detector's alarm or a hard stop
        come within the tick, after its first read of the alarm (as below: the review of f4c8b0b8 found it answered
        with the alarm raised in her idle build, the agent ended with it). Then her park
        once she can be parked: IDLE, her idle hunter built, the game in front, by the agent's own bring-forward in
        this wait with nobody's input since (`_brought`: at once, the owner's answer 3 of 2026-11-25) or with nobody at
        the keyboard or mouse for FRONT_QUIET_S (`_quit_quiet`; the owner's answer (b) of 2026-11-24's third round, kept
        for the game in front already, someone maybe playing at it, or touched since the agent brought it there; and
        once a Lie Detector it waited out is over for her moves, its pass
        dialog seen gone, whoever brought the game forward: the agent's own Lie Detector clicks not anyone's input
        there, `_Quiet`, the owner's option B of its second round; with the dialog seen up, WAITING
        on it, no park), and, the game brought to the front by the agent itself, a look at the pass dialog since that
        has it not up (`_dialog_after_front`: not known counting as up; the review of S1Z-ld-dialog found her park begun
        at the next tick on a look from before it, the dialog up), and none since this agent's start where the agent
        before ended with that dialog not seen gone (`park_unseen`: the review of 994b93f8 found the quit's park
        made into it, the guard's alone held), made (`_park_now`, urgent if the park wanted is: a
        hunt's failure's; a hard stop asked
        as it ran is why she isn't parked, then; one that fails, said so, the loop's failure after it as any: `_broke`),
        how it came out its reply, unless it came out short for the game not in front with time left of the wait
        (`_quit_again`: the person had clicked back on the console, say; its wait goes on), or the Lie Detector's alarm
        came in it (`_lie_holds`: waited out next, `lie`, `_go_on` halting on it, her retreat from it first if any; a
        cycle of her park's, no hunt's reason for no park after it, as `_alarm_came` has it). Not yet, the game behind
        or minimized (as the quit is taken, or sent there in its wait, her park cut short by it among it): brought to
        the front by the agent itself at once, as soon as its gate lets it (`_quit_front`: Windows telling the
        foreground's changes, a key player up, ...; no quiet rule), nothing more in that tick (its wait under Windows'
        foreground lock may take ports.FRONT_WAIT_S, past the wait's end maybe): she parks at the next, the alarm read
        first; none begun once the wait is over. None, said, as soon as
        none can be made (IDLE with no idle hunter; no game window: the game isn't running) or once the wait is over
        (`until`, QUIT_WAIT_S from the quit's taking or the Lie Detector's end for her moves, its pass dialog seen gone;
        why: what else the agent still waits on, `_waiting_not_on_the_game`, the dialog seen up among it, else the
        keyboard or mouse in use all through it with the quiet rule holding her park, whether it was not
        told with the game in front, or the game not brought to the front and why, `_quit_not_front`). WAITING on her
        failed idle build, the window fix's tick first (`_quit_fix`), but none once that wait is over: no try begins
        then (one under way goes on to its end by its own gate, the client not left switched halfway). The Lie
        Detector's alarm come within the tick (a try of the fix's, the bring-forward's wait, her idle build), or a hard
        stop, is the next tick's, the alarm waited out, never answered with it up (the review of ce2e65da found a try
        begun at the wait's end, and the quit answered "not parked" with the alarm come in a try, the agent ended with
        it; the review of dae952ff, the same in a bring-forward's wait straddling the wait's end, and a game brought
        forward then answered "not brought to the front"). Either way, then the agent's end (`_quit_over`:
        `_quit_answer`; a hard stop asked meanwhile halts first: `_halt_stopped`, which answers it)."""
        wait = self._quitting
        why = None
        if self.state is State.HALTED:
            return self._quit_halted(wait)
        if wait.lie:
            return self._lie_gone(wait)
        if wait.restart:
            return self._restart_ends(wait)
        if (wrong := self._wrong_resolution()) is not None:  # (nothing of the agent's own sets it right: at once, but
            if self._hard is not None or self._alarm_up(fail=True):  # not with the alarm or a hard stop come in this
                return  # tick, in her idle build say: the next tick's, halted on it and waited out, or answered by it)
            return self._quit_wrong(wait, wrong)
        if self.state is State.IDLE and self.hunter is None:
            why = "no idle hunter to drive her with"
        elif self.state is State.WAITING and self.why == NO_WINDOW:
            why = NO_WINDOW
        elif (self.state is State.IDLE and self.ports.window.in_front() is True and self._quit_quiet() is None
              and self._dialog_after_front() is None and self.park_unseen() is None):
            with self._lock:  # (a `run --restart` posted since its read above: no park of the old agent's then, the
                restart = wait.restart  # review of S1Z-quit-now having found it run whole after it)
                wait.parking = not restart
            if restart:
                return self._restart_ends(wait)
            by = next((t.cmd.by for t in wait.tickets if getattr(t.cmd, "quit", False)), CTL_STOP)
            want = self.wanted_park
            try:
                self._park_now(by, urgent=want is not None and want.urgent)
            except BaseException as e:  # (answered all the same, its end next: the review of S1X-quit found it left
                # unanswered, the agent halted on the error taking a `ctl hunt` till agent.main gave up on its reply)
                self._quit_over(wait, Reply(False, f"not parked: her park failed ({type(e).__name__}: {e})"))
                raise
            hard = self._hard
            reply = self._said_outcome() if hard is None else Reply(False, f"not parked: stopped by {hard}")
            if self._quit_again(wait, reply):
                return self._go_on()
            if hard is None and self._lie_holds():  # (the Lie Detector come in her park: waited out from the next
                self._no_park_after = None          # tick, `_go_on` halting on it, her retreat from it first if any)
                with self._lock:
                    wait.parking, wait.until, wait.lie = False, float("inf"), True
                return self._go_on()
            self._quit_over(wait, reply)
            return self._go_on()
        else:
            if self.ports.clock.monotonic() < wait.until and self.state is State.WAITING:
                self._quit_fix(f"`{self._who()}`'s wait")  # (her idle build failed: a client of the wrong size set
                # right, if any; no try begun once the wait is over)
                if self._hard is not None or self._alarm_up():  # (come in that try: halted on next, the Lie Detector
                    return                                       # waited out, not answered with it up)
            # (the game behind or minimized: brought to the front at once, as soon as its gate lets it, none begun once
            # the wait is over; brought there, nothing more now: she parks at the next tick, the alarm read first)
            if self._quit_front(bring=self.ports.clock.monotonic() < wait.until):
                return
            if self.ports.clock.monotonic() >= wait.until:
                why = self._waiting_not_on_the_game() or self._quit_not_front()
        if why is not None:
            if self._hard is not None or self._alarm_up(fail=True):  # (come in this tick: the next tick's, halted on
                return                                                # it and waited out, never answered with it up)
            self._quit_over(wait, Reply(False, f"not parked: {why}"))

    def _quit_quiet(self) -> str | None:
        """(a `ctl stop --quit`'s park with the game in front: `_quit_tick`, `_quit_front`) Why it waits, in words
        (IN_USE, or not known: someone is, UNTOLD); None: the game is in front by the agent's own bring-forward in this
        wait, nobody's input since (`_brought`: she parks at once then, the owner's answer 3 of 2026-11-25), or nobody
        has used the keyboard or mouse for FRONT_QUIET_S, by someone's last input its watch has seen (`_quiet_why`: the
        window fix's last Alt+Enter in its wait and the agent's own Lie Detector clicks aside), the rule for the game in
        front already, someone maybe playing at it (the owner's answer (b) of 2026-11-24's third round), or touched
        since the agent brought it there, and, whoever brought it forward, for her park after a Lie Detector the quit
        waited out (its option B of the second round)."""
        return None if self._brought() else self._quiet_why()

    def _brought(self) -> bool:
        """(a `ctl stop --quit`'s wait) Whether the game is in front by the agent's own bring-forward in it (its wait's
        `brought_at`: `_quit_front`, taken for its own there), not seen out of the front since (by the agent's own
        looks, `_quit_front`, or by Windows' word, `_front_left`), nobody's keyboard or mouse input seen since
        (`_someone_since`: someone at the game it brought forward, the quiet rule then, as with it in front already;
        the review of 11bc6e1f found her park begun at once over someone playing at the game the agent had brought
        forward long before, her park held up meanwhile by her idle build, the pass dialog or the desktop's lock), and
        that wait not its wait again after a Lie Detector (`after`: the quiet rule holds her park there, its option
        B)."""
        wait = self._quitting
        at = None if wait is None or wait.after else wait.brought_at
        return at is not None and self._front_left <= at and not self._someone_since(at)

    def _someone_since(self, at: float) -> bool:
        """(a `ctl stop --quit`'s wait: `_brought`, and whether its own bring-forward begun at `at` had someone's input
        in it, `_quit_front`; and whether she may have been moved since her retreat from a Lie Detector it waited out,
        `_quit_lie_over`) Whether someone has used the keyboard or mouse since `at` (the ports' monotonic), from
        OWN_KEYS_SLACK_S before it (Windows tells its last input in GetTickCount's steps, so one at `at` or after it may
        read as up to a step before it: the slack leans toward someone, fail closed; the review of S1J-quit-now found it
        past `at`, a click 40 ms after the bring-forward began taken for nobody's), by someone's last input its watch
        has seen (`_Quiet`: Windows' last input sampled now too, its first sighting kept, the window fix's own Alt+Enter
        and the agent's own Lie Detector clicks aside, an input not told whose yet someone's), or whether that can't be
        told (the desktop's input age not told: fail closed, someone has); with no watch, by Windows' last input as it
        is."""
        age = self._input_age()
        if age is None:
            return True
        now, quiet = self.ports.clock.monotonic(), self._quiet
        if quiet is None:
            last = now - age
        else:
            quiet.observe(now, self.ports.clock.time(), age, self._lie_clicks)
            last = quiet.last()
        return last is not None and last > at - OWN_KEYS_SLACK_S

    def _quit_front(self, bring: bool = True, look: bool = False) -> bool:
        """(a `ctl stop --quit`'s wait, IDLE or WAITING: `_quit_tick`; her hunt's stop for it: `_quit_hunt`; `look`, a
        quit's or `run --restart`'s wait out of a Lie Detector, its pass dialog not known for the game behind or
        minimized: `_cleared`) The game brought to the front by the agent itself, a minimized one restored (the ports'
        window `bring_forward`: the hard stop's check and the switch one step), as soon as its gate lets it
        (`front_refused`, asked here for its words, and again by window.bring_to_front, all through it at once,
        `_fronting`: the owner's answer 3 of 2026-11-25, "the game should be switched to the top immediately and execute
        park", Windows telling the foreground's changes, where it is known, a key player up, no quiet rule; never with
        the Lie Detector's alarm up or not read, after a hard stop, with a takeover's front held, or as anything else
        there forbids it; a restart's look let through RESTART_HOLDS, `_looking`, by the quiet rule still: nobody at the
        keyboard or mouse for FRONT_QUIET_S); in front already, her park waits on the quiet alone (`_quit_quiet`, kept
        as the game in front's, none where it's in front by the agent's own bring-forward in this wait with nobody's
        input since, `_brought`), on a look at the pass dialog since its own bring-forward (`_dialog_after_front`), and,
        in its own wait, on one since the agent's start where the agent before ended with that dialog not seen
        gone (`park_unseen`), those two said first at a client size where no look comes, as they hold it for good
        there (`_park_held`: the review of 994b93f8);
        behind, the wait's own return of it is no longer the game in front (`brought_at` dropped). Come, FrontWatch has
        the game in front by its word (FrontWatch.came: Windows' word of the game leaving the front since it began
        stands), so her hunt's stop's next bring-forward waits for Windows' word of a departure after it, its loss
        counted (UNTOLD_LEFT: `_front_quiet`). When it came is kept
        (`_fronted_at`: her park waits for a look since, and a Lie Detector's dialog is seen gone by looks since alone),
        and, for a quit's (not `run --restart`'s look), taken for the agent's own only where the game was seen out of
        the front as it began (`minimized` and `in_front` both told, not both in front: one not told may have had it in
        front already, someone at it, its `bring_forward` coming at once then) and nobody's keyboard or mouse input came
        in it, from its start, taken before those reads, on (`_someone_since`: its watch's, OWN_KEYS_SLACK_S before it
        among it; not told, someone's: their own click may have brought it, Windows' foreground lock holding the
        agent's back; the review of S1J-quit-now found its start taken after the reads, and its slack past it, a click
        on the game between the two, or 40 ms after its start, taken for nobody's), else, in the quit's wait, said why
        not (FRONT_NOT_KNOWN, INPUT_IN_IT, INPUT_UNTOLD_IN_IT) and her park by the quiet rule (her hunt's stop parks her
        at its next look whoever brought it, as ever; the review of 11bc6e1f found both taken for its own, her park at
        once over someone typing at the game): the wait's `brought_at` (her park at once, `_brought`) and
        `_own_front_at` (the window fix's hold after the game's return guard.BACK_S alone for it, `own_return`); `look`,
        said so (LOOK_FRONT: not a move of hers, its dialog seen then). Why she isn't parked yet is kept (`_quit_note`)
        for its end's words (`_quit_not_front`). Nothing with no game window, nor with the desktop locked or that not
        known (by the desktop port itself, `_lock_why`, kept as why: bringing the game forward mends nothing there, and
        a minimized game's why or her hunt's names no lock), nor, in its own wait (its park's, its look's: not her
        hunt's stop's, whose park waits on no look), with the client at a size the pass dialog isn't looked at and
        nothing of the agent's own sets right (`_kept_size`: the wrong resolution in a Lie Detector's wait, full screen
        or windowed at another size with the window fix off or given up; no look follows the bring-forward there, so it
        mends nothing, as the
        agent's own look after an idle Lie Detector has it; kept as why, QUIT_SIZE, or what
        holds her park there all the same, `_park_held`, the size's words for a look: the audit of S1J; a minimized
        game, its size not known till it's restored, restored once, its size read then, its park's, its look's or a
        restart's look's alike, so none is restored again: the review of 994b93f8), nor, `bring` False (its wait over:
        `_quit_tick`), any bring-forward begun, what stands in the way kept all the same. Whether it brought the game
        there."""
        w = self.ports.window
        began = self.ports.clock.monotonic()  # (its start, before the reads: input from then on may have brought it)
        try:
            present, minimized, front = w.present(), w.minimized(), w.in_front()
        except Exception as e:  # (the ports can't tell: nothing brought forward)
            return self._quit_note(f"where the game window is can't be told ({type(e).__name__}: {e})")
        if present is not True:
            return False
        if (lock := self._lock_why()) is not None:  # (the desktop port's own word, whatever the state's why: the review
            return self._quit_note(lock)            # of S1Z-quit-now found a minimized game, or her hunt's, brought
            # forward behind the lock, the why "the game is minimized" or her hunt's own)
        wait = self._quitting
        if minimized is False and front is True:
            if look or wait is None:  # (a look's, her hunt's stop's: the quiet and the agent's own bring-forward alone)
                why = self._quit_quiet() or (None if look else self._dialog_after_front())
                if why == DIALOG_UNKNOWN and (size := self._kept_size()) is not None:  # (no look comes at that size)
                    why = f"{why}: {size}"
                return self._quit_note(why, front=True)
            # (its own park: at a client size no look comes, what holds it on the pass dialog holds it for good, no
            # quiet lifting it, so that's said first: `_park_held`, FRONT_UNSEEN, KEPT_UNSEEN; the review of 994b93f8
            # found the quiet rule, the dialog's words or a park made said there)
            size = self._kept_size()
            held = self._park_held(size)
            if held is not None and size is not None:
                return self._quit_note(held, front=True, size=size)
            return self._quit_note(self._quit_quiet() or held, front=True, size=size)
        if wait is not None:  # (seen out of the front: a return of it since isn't the wait's own bring-forward's)
            wait.brought_at = None
        # (its own wait's, its park's or its look's, not her hunt's stop's, whose park waits on no look: at a client
        # size the pass dialog isn't looked at and the window fix won't set right, no look follows its bring-forward,
        # her park after it waiting for one, so none is made, as the agent's own look after an idle Lie Detector
        # makes none there: the audit of S1J found the game pulled over the person's window at once and again each
        # time it was behind, their keys landing in the game, her park never coming; brought to the front by the
        # person she parks by the quiet rule, but not where her park waits on a look all the same, `_park_held`: the
        # agent's own bring-forward made already, a minimized game whose size it didn't know restored once, or the
        # agent before having ended with the dialog not seen gone; the review of 994b93f8 found QUIT_SIZE said there)
        if wait is not None and (size := self._kept_size()) is not None:
            held = None if look else self._park_held(size)
            return self._quit_note(size if look else held or QUIT_SIZE.format(size=size), size=size)
        restart = self._restarting
        self._looking, self._fronting = look, not restart  # (a quit's own at once; a restart's look by the quiet rule)
        try:
            why = self.front_refused()
            if why is None and self._alarm_up(fail=True):
                why = "the Lie Detector's alarm is up"
            if why is not None:
                return self._quit_note(why)
            if not bring:
                return False
            forward = getattr(w, "bring_forward", None)
            left = self.front.departures()  # (Windows' word of the game leaving the front from here on stands)
            try:
                came = forward is not None and bool(forward())
            except Exception as e:
                return self._quit_note(f"Windows didn't bring it there ({type(e).__name__}: {e})")
        finally:
            self._looking = self._fronting = False
        if not came:
            return self._quit_note("Windows didn't bring it there")
        self.front.came(left)  # (in front by its own word: only a departure told after it opens her hunt's stop's gate)
        now = self._fronted_at = self.ports.clock.monotonic()
        self._front_clear = False
        self._quit_fronts += 1
        if minimized is None or front is None:  # (not known out of the front: maybe in front already, someone at it)
            not_own = FRONT_NOT_KNOWN
        elif self._input_age() is None:
            not_own = INPUT_UNTOLD_IN_IT
        else:  # (someone's input from its start on, by the watch her park goes by: the same sightings, `_brought`)
            not_own = INPUT_IN_IT if self._someone_since(began) else None
        if not_own is None and not restart:  # (a quit's own: her park at once, the window fix's hold BACK_S alone)
            self._own_front_at = now
            if wait is not None:
                wait.brought_at = now
        self._quit_note(None)
        # (minimized, its size not known till it's restored: read now, its park's, its look's and a restart's look's
        # alike, so at a size the pass dialog isn't looked at none is restored again, its next minimize knowing it,
        # `_kept_size`, said; the review of 994b93f8 found a quit's and a restart's look restoring it again each time it
        # was minimized, till the dialog's bound)
        size = self._kept_size() if wait is not None and minimized is True else None
        if restart:  # (`run --restart`'s look: by the quiet rule)
            said = f"`{RUN_RESTART}`: nobody has used the keyboard or mouse for {FRONT_QUIET_S:g} s: {LOOK_FRONT}"
        elif look:
            said = f"`{self._who()}`: {LOOK_FRONT}"
        else:
            waiting = self._waiting_not_on_the_game()
            head = f"`{self._who()}`: the game " + ("restored and " if minimized is True else "")
            if size is not None:
                said = (f"{head}brought to the front by the agent at once, its client's size not known while it was "
                        f"minimized: no look at the pass dialog follows there, so none more ({size})")
            elif wait is not None and wait.after:
                said = f"{head}brought to the front by the agent at once: {QUIT_QUIET} (the agent's own Lie Detector " \
                       "clicks aside)"
            elif not_own is not None and wait is not None:  # (its park by the quiet rule, as with the game in front
                # already; her hunt's stop's parks her at its next look whoever brought it: `_quit_hunt`)
                quiet = (QUIT_QUIET if waiting is None else
                         QUIT_QUIET.replace("she parks once ", "she parks once that's over and ", 1) + f" ({waiting})")
                said = f"{head}brought to the front at once, not taken for the agent's own ({not_own}): {quiet}"
            else:
                said = (f"{head}brought to the front by the agent at once: "
                        + ("she parks" if waiting is None else f"she parks once that's over ({waiting})"))
        if size is not None and (restart or look):  # (a look's restore: none more there)
            said += (f"; restored, its client's size not known while it was minimized: no look at the pass dialog "
                     f"follows there, so none more ({size})")
        self.log(f"agent: {said}")
        return True

    def _lock_why(self) -> str | None:
        """The desktop locked (LOCKED), or whether it is not known (LOCK_UNKNOWN: it can't be told, or the port raises);
        None: not locked, or no desktop port. Nothing said, nothing paged (`_desktop_check` pages)."""
        desktop = getattr(self.ports, "desktop", None)
        if desktop is None:
            return None
        try:
            locked = desktop.locked()
        except Exception:
            locked = None
        return None if locked is False else LOCKED if locked is True else LOCK_UNKNOWN

    def _quit_note(self, why: str | None, front: bool = False, size: str | None = None) -> bool:
        """Why she isn't parked yet in a `ctl stop --quit`'s wait, in words (`_quit_why`; None: nothing stands in the
        way), whether it's the keyboard or mouse in use (`_quit_in_use`: IN_USE, the gate's words start so), whether
        the game was in front then (`_quit_in_front`, `front`: the quiet rule alone stood in the way), and the client's
        size in words where it's one the pass dialog isn't looked at, as its own wait read it last, the game in front or
        not, nothing in the way too (`_quit_size`, `size`: no bring-forward of the agent's own there, `_kept_size`; its
        rule then, `_size_rule`, as `ctl status` says it: the review of 8b5753a1 found the at-once rule said there once
        nothing stood in the way, the agent waiting on her idle build), said in lab/agent.log once a change. False."""
        if why is not None and why != self._quit_why:
            who = self._who()
            self.log(f"agent: `{who}`: she doesn't park yet: {why}" if not self._restarting else
                     f"agent: `{who}`: the game not brought to the front to look at the pass dialog: {why}")
        self._quit_why, self._quit_in_use = why, why is not None and why.startswith(IN_USE)
        self._quit_in_front = front and why is not None
        self._quit_size = size
        return False

    def _quit_not_front(self) -> str:
        """(a `ctl stop --quit`'s wait over with no park made: `_quit_tick`; her hunt's stop for it, `_stop_waited_on`)
        Why, in words, by what last stood in the way (`_quit_note`): the pass dialog after the agent's own bring-forward
        (`_dialog_after_front`: seen up, or no look since, DIALOG_LEFT, DIALOG_UNKNOWN); the keyboard or mouse in use
        all through it (KEPT_IN_USE); with the game in front, whether it was in use not told (UNTOLD_IN_FRONT: nothing
        needed bringing forward, the review of dae952ff found it said as the game not brought to the front); else the
        game not brought to the front and why (its gate's words, Windows not bringing it), or, nothing said since the
        agent brought it there, sent behind again each time before she parked (SENT_BEHIND: `_quit_fronts`; with the
        quit's own bring-forward at once, the keyboard's or mouse's use no longer holds it back, the owner's answer 3 of
        2026-11-25), or not brought there with nothing said; what holds her park on that dialog for good at a client
        size where no look comes (`_for_good`: FRONT_UNSEEN, the agent having brought the game there itself, a
        minimized game restored once, say, and KEPT_UNSEEN, TAKEN_UNSEEN; the review of 994b93f8 found "the game
        wasn't brought to the front" said of a game the agent had restored, and the dialog's words with no Lie
        Detector come); the game
        not set back and brought to the front by anyone, the agent bringing it there itself at no client size the pass
        dialog isn't looked at (QUIT_SIZE_END, the size's words: `_quit_size`, the game behind; the audit of S1J found
        KEPT_IN_USE said there, "she parks only 10 s after its last use", the keyboard's and mouse's use holding
        nothing; in use with the game in front at that size, KEPT_IN_USE all the same; the review of 8b5753a1 found
        "the game wasn't brought to the front" said of a game the person had brought there and played)."""
        why = self._quit_why
        if why is None:
            return SENT_BEHIND if self._quit_fronts else f"the game wasn't brought to the front in {QUIT_WAIT_S:g} s"
        if why == DIALOG_LEFT or why.startswith(DIALOG_UNKNOWN) or _for_good(why):  # (the size's words in it there)
            return why
        if self._quit_in_use:
            return KEPT_IN_USE
        if self._quit_in_front:
            return UNTOLD_IN_FRONT
        if self._quit_size is not None:  # (behind at that size: never set back and brought there)
            return QUIT_SIZE_END.format(size=self._quit_size)
        return f"the game couldn't be brought to the front in {QUIT_WAIT_S:g} s ({why})"

    def _size_rule(self, why: str | None, size: str) -> tuple[str, str | None]:
        """(a `ctl stop --quit`'s own wait at a client size the pass dialog isn't looked at and the window fix won't set
        right, `_quit_size`: `ctl status`'s `_quit_status` and a command's refusal, `_quitting_words`) Its rule there in
        words, and why she isn't parked yet beside it (None: the rule says it): what holds her park for good there,
        whoever brings the game forward (`_for_good`: FRONT_UNSEEN, KEPT_UNSEEN, TAKEN_UNSEEN), or, nothing of the
        agent's own brought forward there, she parks once someone has set it back and brought it there and nobody has
        used the keyboard or mouse for FRONT_QUIET_S (QUIT_SIZE), the keyboard's or mouse's use with the game in front
        beside it; waiting on what the game in front doesn't mend (`_waiting_not_on_the_game`: her idle hunter's build
        failing at that very size, full screen or windowed at another size with the window fix off or given up, among
        it), once that's over too
        (QUIT_SIZE_WAITS). The review
        of 994b93f8 found the rule of the game brought forward at once said there, and QUIT_SIZE's of a park that
        couldn't come; the review of 8b5753a1, its "brought there, she parks" said where her idle hunter can't be
        built."""
        if why is not None and _for_good(why):
            return why, None
        waiting = self._waiting_not_on_the_game()
        rule = QUIT_SIZE.format(size=size) if waiting is None else QUIT_SIZE_WAITS.format(size=size, waiting=waiting)
        return rule, None if why == QUIT_SIZE.format(size=size) else why

    def _restart_ends(self, wait: _QuitWait) -> None:
        """(`run --restart`'s quit whose new agent takes her park over, `_first_park`: IDLE or WAITING, or halted on an
        error, or once what it waited out is over; the owner's answer (a) of 2026-11-24's third round) The agent ends at
        once, with no park of its own and no wait for
        the game: unless one is wanted already (a crash's, a Lie Detector's, a park's or retreat's that came out short,
        her hunt's stop's), the park a quit would have made is wanted (none with no game window: nothing to park),
        passed to the new agent in lab/session.json as a clean end keeps it (`_kept`: its guard makes it once the game
        is in front and nobody plays her, by its own rules and mode, never bringing the game forward), said in its reply
        and lab/agent.log, nobody paged (`_quit_answer`: the new agent takes her over). But with the Lie Detector's
        alarm up now (`_lie_holds`: come after the tick's first read, in her idle build say, or as an error's halt
        lasts), not yet: it's waited out first (`lie`), the agent halting on it at the next tick (her retreat from it
        first where one may be made, `_alarm_came`; an error's halt lifted onto it, `_quit_halted`; its alarm gone by
        then, as at a clear, `_lie_gone`), then the end once its clear's settle is over and its pass dialog is seen
        gone, PASS_DIALOG_S from the clear at most, or QUIT_WAIT_S from its taking where that's later (`_cleared`,
        `_dialog_bound`, `_quit_lie_over`): the review of dae952ff found the agent ended with the alarm up there."""
        if self._lie_holds():  # (a Lie Detector under way: waited out first, never ended on)
            with self._lock:
                wait.lie, wait.until = True, float("inf")
            return
        if self.wanted_park is None and not self._no_game():
            by = next((t.cmd.by for t in wait.tickets if getattr(t.cmd, "restart", False)), RUN_RESTART)
            self.wanted_park = WantedPark(f"`{RUN_RESTART}` with no hunt running ({self._state_text()})", False,
                                          self.ports.clock.time(), by)
        wrong = self._wrong_resolution()  # (the game at the wrong resolution: said, the new agent finding it so too)
        self._quit_over(wait, Reply(False, f"not parked: {RESTARTS}" + ("" if wrong is None else f"; {wrong}")))

    def _quit_wrong(self, wait: _QuitWait, wrong: str) -> None:
        """(a `ctl stop --quit`'s wait, IDLE or WAITING, `run --restart`'s taken as one among it: `_quit_tick`) The
        game's client at the wrong resolution (`_wrong_resolution`, `wrong` its words: windowed at 1920x1080, or at
        another size than its native 1366x768 that Alt+Enter twice came back to, set in the game's options), where
        nothing that needs her eyes runs and nothing of the agent's
        own sets it right, so no park of hers comes in its wait (the owner's answer of 2026-12-01): answered at once,
        not parked, its why those words, the park a quit would have made wanted unless one is already (none with no
        game window: nothing to park; none with no map between hunts, where a quit makes none, no idle hunter to drive
        her with, and a park kept would promise the next start one it can't make: the review of a5cf61a7), kept for
        the next start or for the new agent as any quit's not parked (`_quit_answer`: where she is said, and paged),
        said in lab/agent.log; then the agent's end. Never with the Lie
        Detector's alarm up or a hard stop asked since the tick's first read of the alarm (`_quit_tick` leaves those to
        the next tick: the alarm waited out, `_quit_waits_out`, the hard stop's own answer, `_halt_stopped`), so the
        agent never ends with the alarm up, its key player's recording cut."""
        if self.wanted_park is None and self.map_id and not self._no_game():
            by = next((t.cmd.by for t in wait.tickets if getattr(t.cmd, "quit", False)), CTL_STOP)
            self.wanted_park = WantedPark(f"`{self._who()}` with no hunt running ({wrong})", False,
                                          self.ports.clock.time(), by)
        self.log(f"agent: `{self._who()}`: {wrong}: nothing of the agent's own sets it right, so no park comes")
        self._quit_over(wait, Reply(False, f"not parked: {wrong}"))

    def _quit_status(self) -> str | None:
        """(`ctl status`'s snapshot) What a `ctl stop --quit` or `run --restart` taken and not answered yet waits on, in
        words (its rule: QUIT_PARKS, after a Lie Detector it waited out QUIT_PARKS_AFTER, her hunt's stop's while a
        session runs with no wait of its own made QUIT_HUNT_PARKS: the review of S1J-quit-now found the quiet rule said
        there; `run --restart`'s taken as a quit, `_first`, the quit's with why; at a client size the pass dialog isn't
        looked at, QUIT_SIZE, the agent bringing nothing forward, or what holds her park there for good: `_quit_size`,
        `_size_rule`, the audit of S1J and the review of 994b93f8); None: none taken, or answered (the agent's end
        next: its `stopping` says so)."""
        with self._lock:
            at, said, wait, restart = self._quit_at, self._quit_said, self._quitting, self._restarting
            why, hunting, who, first = self._quit_why, self.session is not None, self._who(), self._first
            size = self._quit_size
        if at is None or said is not None:
            return None
        head = f"`{who}`" + ("" if restart or first is None else f" (the new agent won't take her park over: {first})")
        if wait is not None and wait.lie:
            dialog = self._dialog_why  # (its settle over, its pass dialog not seen gone yet: `_cleared`)
            return f"{head} waits out the Lie Detector" + ("" if dialog is None else f" ({dialog})") + (
                ", then the agent ends" if restart else
                f", then, where a park is wanted after it, {QUIT_PARKS_AFTER}, within {QUIT_WAIT_S:g} s, then the "
                "agent ends")
        if restart:
            return f"{head}: the agent ends once what moves her is over, the park it wants passed to the new agent"
        if wait is not None and wait.parking:
            return f"{head}: she parks, then the agent ends"
        until = at + QUIT_WAIT_S if wait is None else wait.until
        left = max(0.0, until - self.ports.clock.monotonic())
        rule = (QUIT_PARKS_AFTER if wait.after else QUIT_PARKS) if wait is not None else (
            QUIT_HUNT_PARKS if hunting else QUIT_PARKS)
        if wait is not None and size is not None:  # (no bring-forward of the agent's own there: its rule then)
            rule, why = self._size_rule(why, size)
        return (f"{head}: {rule}, within {left:.0f} s, then the agent ends"
                + ("" if why is None else f" (not yet: {why})"))

    def _quit_halted(self, wait: _QuitWait) -> None:
        """(a `ctl stop --quit` waiting, HALTED) On the Lie Detector: waited out (`_quit_waits_out`). On an error, the
        first time: out of it as `ctl park` takes her out of it (the minor of run G's audit: from an error's halt she
        parks as `ctl park` parks her from one), said, `_settle` (the alarm up: HALTED on it, waited out; else IDLE or
        WAITING), and its wait goes on from there at once; one that halts it again, or any other halt (the Truth Booth,
        a hard stop's), answered with no park (`_halted_quit`). `run --restart`'s on an error: no halt lifted, the
        agent's end at once, the park it wants passed to the new agent (`_restart_ends`), but with the Lie Detector's
        alarm up (`_lie_holds`: an error's halt doesn't halt on it, `_halted_tick`), out of it onto the Lie Detector's
        halt as the quit's goes, its Lie Detector waited out first (`lie`; its alarm gone before the agent halts on it,
        as at a clear, `_lie_gone`), then the end, the park wanted after it passed on (`_quit_lie_over`): the review of
        dae952ff found it ended with the alarm up, the key player's recording cut and the new agent halted on it."""
        if self.halt is Halt.LIE_DETECTOR:
            return self._quit_waits_out(wait)
        lie = self.halt is Halt.ERROR and wait.restart and self._lie_holds()
        if self.halt is Halt.ERROR and wait.restart and not lie:
            return self._restart_ends(wait)
        if self.halt is Halt.ERROR and not wait.lifted:
            with self._lock:
                wait.lifted = True
                if lie:
                    wait.lie, wait.until = True, float("inf")
            self.log(f"agent: `{RUN_RESTART}` halted on an error ({self.why}) with the Lie Detector's alarm up: out "
                     "of it onto the Lie Detector's halt, to wait that out first" if lie else
                     f"agent: `{self._who()}` halted on an error ({self.why}): out of it as `ctl park` takes her out "
                     "of it, to park her")
            self._settle()
            if self._quitting is wait and (self.state is not State.HALTED or self.halt is Halt.LIE_DETECTOR):
                return self._quit_tick()
            return
        self._quit_over(wait, self._halted_quit())

    def _quit_waits_out(self, wait: _QuitWait) -> None:
        """(a `ctl stop --quit` waiting, HALTED on the Lie Detector: its alarm up, or its clear's settle or its pass
        dialog's wait under way, `_cleared`) The
        owner's answer 1 of 2026-11-24: it waits it out, no countdown meanwhile, the agent and its key player up all
        through (the alarm, the recording, her retreat where one was made, every input stopping at the countdown's end
        or once a test shows, the pages: as with no quit asked), said once (`told`), in lab/agent.log and in HALTED's
        why (`ctl status`: `_lie_why`), and to each stop or park waiting with it then (`_with_quit`: its reply, the
        quit's, minutes on maybe, past its console's wait; one posted from then on is told so as it's posted,
        `_quit_posted`); at the clear, once its settle is over, `_cleared` answers it or has it wait again
        (`_quit_lie_over`). But for a halt that won't clear by itself (`_lie_ends`: no key player up to clear its alarm;
        its alarm still up past the longest cycle the game makes, QUIT_LIE_S from its sighting): then answered with no
        park, the alarm up (its words: `_quit_answer`)."""
        if (why := self._lie_ends()) is not None:
            return self._quit_over(wait, Reply(False, f"not parked: {why}"))
        if wait.told:
            return
        with self._lock:
            wait.lie = wait.told = True
            wait.parking, wait.until = False, float("inf")
            waiting = [ticket for ticket in wait.tickets if not getattr(ticket.cmd, "quit", False)]
        waits = RESTART_WAITS_OUT if wait.restart else self._said_as(QUIT_WAITS_OUT)
        self.log(f"agent: the Lie Detector: {waits} (its alarm, its recording, her retreat where one is made and its "
                 "pages go on as with no quit asked)")
        self._to(State.HALTED, Halt.LIE_DETECTOR, why=self._lie_why(ALARM_UP if self._cleared_at is None else
                                                                     self._dialog_why or ALARM_CLEARED))
        for ticket in waiting:
            ticket.answer(self._with_quit(ticket.cmd, wait))

    def _lie_ends(self) -> str | None:
        """(HALTED on the Lie Detector, a `ctl stop --quit` waiting it out) Why its halt won't clear by itself (None:
        it will, or it has, its settle under way): no key player up (the ports' input; not known counts: none to clear
        an answered one's alarm, as one started again refuses to start with it up and the Keeper holds it: an alarm
        left up by the agent before, NO_CLEARER), or its alarm still up past the longest cycle the game makes
        (QUIT_LIE_S from its sighting, its record's `at`, else from the halt's start: RAN_ON). The Truth Booth seen in
        its cycle halts on it (`_halted_tick`), answered there (`_quit_halted`)."""
        if self._cleared_at is not None:
            return None
        try:
            up = self.ports.input.up()
        except Exception:
            up = None
        if up is not True:
            return NO_CLEARER
        at = (self._cycle_info or {}).get("at")
        began = at if isinstance(at, (int, float)) and not isinstance(at, bool) else self._cycle_began
        return RAN_ON if self.ports.clock.time() - began >= QUIT_LIE_S else None

    def _lie_holds(self) -> bool:
        """(a `ctl stop --quit` to be answered: the park or retreat made or let run for it over, `_quit_after`, her park
        for it, `_quit_tick`) Whether it waits out the Lie Detector instead (the owner's answer 1 of 2026-11-24): the
        agent halted on it (its alarm up, or its clear's settle or its pass dialog's wait under way), or its alarm up
        (the ports'; the agent
        halts on it next, or an error's halt, which doesn't, lifted first: `_quit_halted`) but for the Truth Booth seen
        in its cycle (no clear comes by itself); never once a hard stop or the agent's end is asked (a hard stop's gate
        shut among them), nor halted on anything else. An alarm that can't be read holds nothing."""
        if self._quit is not None or self._hard is not None or client.stopped() is not None:
            return False
        if self.state is State.HALTED and self.halt is not Halt.ERROR:
            return self.halt is Halt.LIE_DETECTOR
        try:
            info = self.ports.alarm.info()
        except Exception:
            return False
        return info is not None and TRUTH_BOOTH not in (info.get("forms") or ())

    def _quit_lie_over(self, wait: _QuitWait, out: Outcome | None, no_park: str | None,
                       held: str | None = None) -> bool:
        """(a `ctl stop --quit` waiting out the Lie Detector, over for her moves, its pass dialog seen gone after its
        clear's settle: `_cleared`, `out` her retreat or park in that cycle, `no_park` why none is wanted after it; its
        alarm gone before the agent halted on it, so too: `_lie_gone`; or `held`, why it isn't over, its dialog not seen
        gone by the quit's own bound, `_dialog_bound`) Whether it's answered now: no park wanted after that cycle
        (`no_park`: a session left unanswered, one taken over), none made, said; her retreat or park in that cycle got
        her there (no park wanted since) and nobody's keyboard or mouse input seen since its pass dialog was last seen
        up in that cycle, wherever that falls, the alarm up too, its close among it (`_unmoved_since`: or, not seen, its
        test's end; `_someone_since`: the agent's own Lie Detector clicks aside), parked, where; with such input seen,
        she may have been moved since (UNMOVED_INPUT; where she is said so, `_moved_since`, `_left`), so a park is
        wanted after it, said, and it goes on as where her retreat fell short (the review of 126edf74 found "parked"
        said from her retreat alone, the person having closed the dialog and played her; the review of cf1c4bfc, so
        still for a close before the clear's settle ended, the usual case; and the review of 27904200, for a key right
        after the close); `run --restart`'s, the agent's end now, the park wanted after it passed to the new agent;
        `held`, not parked, the dialog's words its why (with the client's size where no look can come, `_kept_size`),
        the park wanted after it kept for the next start, or passed to the new agent, with its dialog not seen gone
        said, so that agent holds it, every park of hers with it, till a look has the dialog not up (`park_unseen`: one
        rule wherever her retreat got her, the audit of S1J having found that park made by it blind to the dialog, its
        look not known, where her retreat fell short, and none kept where it got her there, UNMOVED_UNKEPT, against the
        park kept for the next start). Where it's `held`, that dialog is kept for the next start apart from any park,
        parked or not, no park after the cycle too (`_park_unseen`, the crash marker's `dialog`: the audit of run J
        found it kept inside a kept park alone, none where her retreat got her there), and the dialog's words are in
        each reply, after the rest (the audit of ded92acf
        found a restart's parked reply at its bound dropping them). Else its wait starts again, QUIT_WAIT_S from now,
        the dialog's close (`_quit_at`), said: she parks once nobody has used the keyboard or mouse for FRONT_QUIET_S
        whoever brought the game forward (`after`: the owner's option B of 2026-11-24's second round, kept by the
        owner's answer 3 of 2026-11-25, which doesn't reach it), the agent's own Lie Detector clicks not anyone's input
        there (`_Quiet`), the agent bringing the game to the front itself at once where it's behind (that answer 3),
        nor her park made with the dialog seen up (WAITING on it, `_why_waiting`)."""
        if held == DIALOG_UNKNOWN and (size := self._kept_size()) is not None:  # (no look can come at that size: the
            held = f"{held}: {size}"                                             # person's to set it back)
        dialog = "" if held is None else f"; {held}"  # (its bound: the dialog's words kept in any reply)
        if held is not None:  # (its dialog not seen gone: the next agent holds her parks for a look, `park_unseen`,
            self._park_unseen = True  # parked or not, a park kept or not, the crash marker's `dialog`)
        if no_park is not None:
            self._quit_over(wait, Reply(False, f"not parked: no park after the Lie Detector ({no_park}){dialog}"))
            return True
        if out is not None and out.there and self.wanted_park is None:
            if not self._someone_since(self._unmoved_since()):  # (no input of anyone's that may have moved her)
                self._quit_over(wait, Reply(True, _whose(out) + out.said() + dialog))
                return True
            # (someone's input since: she may not be where her retreat left her, so a park is wanted after it, as with
            # her retreat short: the review of 126edf74 found "parked" said from her retreat alone, the person having
            # played her after closing the dialog; at its bound too, its dialog kept as not seen gone above)
            self.wanted_park = WantedPark(AFTER_LIE_DETECTOR, False, self.ports.clock.time(), LIE_DETECTOR_WANTED)
            self._moved_since = out
            self.log(f"agent: {UNMOVED_INPUT}: she may not be where her retreat left her, so a park is wanted after it")
        if wait.restart:
            over = "the Lie Detector is over" if held is None else held
            self._quit_over(wait, Reply(False, f"not parked: {over}: {RESTARTS}"))
            return True
        if held is not None:
            self._quit_over(wait, Reply(False, f"not parked: {held}"))
            return True
        now = self.ports.clock.monotonic()
        with self._lock:
            self._quit_at = now
            wait.lie = wait.told = False
            wait.until, wait.after = now + QUIT_WAIT_S, True
            self._quit_why, self._quit_in_use, self._quit_in_front, self._quit_fronts = None, False, False, 0
            self._quit_size = None
        self.log(f"agent: `{self._who()}`: the Lie Detector is over, its pass dialog seen gone: {QUIT_PARKS_AFTER}, "
                 f"within {QUIT_WAIT_S:g} s, then the agent ends")
        return False

    def _unmoved_since(self) -> float:
        """(a quit whose Lie Detector's cycle had her retreat get her there, no park wanted: `_quit_lie_over`) From when
        someone's keyboard or mouse input may have moved her (the ports' monotonic): the last look that had its pass
        dialog up in this cycle (nothing moves her while it's up: the owner's answer 2 of 2026-11-24's second round;
        `_dialog_up_at`, followed while the agent halts on it or a hunt waits on it, its alarm up too), wherever that
        falls, before the alarm's clear or its settle's end too (the alarm clears lie_recorder.END_S after the Lie
        Detector was last seen, so a person who answers it closes the dialog with the alarm up as a rule, then may play
        her), so its close counts, whoever's but the agent's own click (`_someone_since`'s watch: the Violetta
        watcher's OK), as does whatever came after it, the game out of view or at another size meanwhile among it (fail
        closed: Windows tells one last input, sampled every QUIET_LOOK_S then, `_nap`, and the dialog is looked at
        every localization.service.DIALOG_LOOK_S, so a key right after the close can't be told from the close itself:
        UNMOVED_INPUT); with none of it seen up in this cycle (the game out of view or at another size all through it,
        say), its test's end at the latest (END_S before the clear: the dialog shows after the test; fail closed). The
        review of cf1c4bfc found input between a close before the clear and its settle's end never counted, the
        settle's end taken for the start: "parked" said from her retreat alone, the person having closed the dialog and
        played her; the review of 27904200, a key 0.2 s after the close uncounted, the first look without the dialog
        taken for the close."""
        up = self._dialog_up_at
        return self._cleared_at - END_S if up is None else up

    def _wait_unmoved_since(self) -> float:
        """(a quit of a hunt waiting on the Lie Detector answered at the session's end, the Lie Detector not waited out:
        `_said_wait_quit`) As `_unmoved_since`, for the cycle the session's wait handed over (`_handed`: the agent's
        `_cleared_at` not its own yet): the last look that had its pass dialog up in it (`_dialog_up_at`, followed in
        that wait), else its test's end, END_S before the session's clear, or before now with its alarm up at that
        wait's last read (the Lie Detector seen within END_S then: fail closed)."""
        up = self._dialog_up_at
        if up is not None:
            return up
        handed = self._handed
        cleared = None if handed is None else handed[2]
        return (self.ports.clock.monotonic() if cleared is None else cleared) - END_S

    def _lie_gone(self, wait: _QuitWait) -> None:
        """(a `ctl stop --quit` to wait out the Lie Detector, `lie`, the agent not halted on it: its alarm gone between
        the read that had the quit wait it out, at her park's end for it, `_quit_tick`, or at the end of a park,
        retreat or hunt's stop made or let run for it, `_quit_after`, and the agent's settle after that) As at a clear
        of the agent's own: HALTED on it, cleared now, her last outcome its cycle's, its record not known (a test never
        seen in it, so the longest warning's lead and UNSEEN_TEST_S from now: owner question 36), so `_cleared` waits
        that and RESUME_SETTLE_S, wants the guard's park after it unless she's there, none after a hunt left unanswered
        or taken over (`_no_park_after`), then has the quit answered or waiting again (`_quit_lie_over`):
        never a park at once with the person maybe at the game, nor a wait with no end. The review of ce2e65da found
        her parked again at once after a Lie Detector come in her park, and the quit left unanswered with the game
        behind."""
        clock = self.ports.clock
        self._cycle_info, self._cycle_began, self._cycle_outcome = None, clock.time(), self.last_outcome
        self._cleared_at, self._dialog_why, self._in_cycle = clock.monotonic(), None, True
        self.log("agent: the Lie Detector's alarm cleared")
        self._to(State.HALTED, Halt.LIE_DETECTOR, why=self._lie_why(ALARM_CLEARED))

    def _lie_why(self, why: str) -> str:
        """HALTED's why on the Lie Detector (`why`: ALARM_UP, ALARM_CLEARED, the pass dialog's: DIALOG_UP, DIALOG_LEFT,
        DIALOG_UNKNOWN), ALARM_LEFT in place of ALARM_UP while the alarm up is the one up as the agent started
        (`_left_alarm`: halted on it again after a hard stop's `ctl resume`, say), as the start's halt and `ctl resume`
        word it (the minor of run H's hand-off found ALARM_UP said there while `ctl resume` said ALARM_LEFT), with
        QUIT_WAITS_OUT while a `ctl stop --quit` waits it out (`ctl status`, lab/agent.log; `run --restart`'s
        RESTART_WAITS_OUT); DIALOG_UNKNOWN with nothing waiting on it, with what the agent's own look does: IDLE_LOOK
        where it can come; IDLE_SPENT once its tries for this clear are all made (`_idle_tried`: from the last on,
        whatever the game's view; the review of a4df5fc1); else that it doesn't, why with it (`idle_yours`:
        `_idle_never`, the review of 370c3621 having found IDLE_LOOK said where it never came); and with a quit's or a
        restart's look at it, at a client size the dialog isn't looked at and the window fix won't set right, that it
        doesn't come there (`idle_yours`, `_kept_size`: the audit of S1J)."""
        if why == ALARM_UP and self._left_alarm():
            why = ALARM_LEFT
        wait = self._quitting
        if wait is None and why == DIALOG_UNKNOWN:
            if self._idle_tried():
                return f"{why}; {IDLE_SPENT}"
            never = self._idle_never()
            return f"{why}; {IDLE_LOOK if never is None else idle_yours(never)}"
        if wait is None or not wait.lie:
            return why
        waits = f"{why}; {RESTART_WAITS_OUT if wait.restart else self._said_as(QUIT_WAITS_OUT)}"
        size = self._kept_size() if why == DIALOG_UNKNOWN else None
        return waits if size is None else f"{waits}; {idle_yours(size)}"

    def _quit_fix(self, where: str) -> None:
        """(a `ctl stop --quit`'s wait for the game, WAITING: her idle build failed; and a Lie Detector's pass dialog's
        wait, HALTED, its look not known with the game in front at another size, quit or not: `_cleared`, a session's
        resume `_halted`, `dialog_unseen`) The window fix's tick (each
        feature's `quit_tick(now)`, where it has one: agent.care.WindowFeature), by its own rules and gate (the game in
        front already, never brought forward, nobody playing her, [checks] window_size_fix, its bound), its Alt+Enter
        let through QUIT_HOLDS (`_fixing`: `front_refused`), so a client at a size her eyes can't read (full screen,
        say) is set right once the game is in front (the person's or the quit's own: `_quit_front`) and she parks
        within that wait where there's time for it (the minor of
        run G's audit, by the owner's decision of 2026-11-19: the agent sets a wrong window size right itself; its
        hold after the game's return, twice guard.BACK_S, is for the person's, so the quit's own bring-forward at once
        with nobody's input since holds it guard.BACK_S alone, its looks blind to a touch that soon after a return,
        `own_return`, its try STEADY_S on from its first WAIT_POLL_S tick past that); never
        with the Lie Detector's alarm up (or not read), nor once a hard stop or the agent's end is asked, nor once that
        wait is over (`_quit_tick`: no try begun then); a try ends at its gate's next check for a `ctl stop` or `ctl
        park` waiting with the quit, as between hunts, or for the running session's stop asked in its resume's wait,
        and none starts while one does (`command_waiting`). Nothing else of the agent's own runs in that wait; one that
        fails is said once a kind, and stops nothing, in the words of the wait it ran in (`where`: DIALOG_WAIT,
        RESUME_DIALOG_WAIT, the quit's; the review of 126edf74 found one in the dialog's wait with no quit taken said as
        `ctl stop --quit`'s). When its last
        Alt+Enter was answered is kept (`_own_keys_at`: the feature's `pressed_at`), so the quit's quiet rule takes the
        inputs from that try's start to it for the agent's own, not someone's (its watch's `keys`: `_Quiet`)."""
        if self.stopping() is not None or client.stopped() is not None or self._alarm_up(fail=True):
            return
        now = self.ports.clock.monotonic()
        for feature in self.features:
            tick = getattr(feature, "quit_tick", None)
            if tick is None:
                continue
            if self.stopping() is not None:
                return
            self._fixing = True
            try:
                tick(now)
            except Exception as e:
                self._say_once(("quit tick", id(feature), type(e)), f"agent: a feature's tick in {where} failed "
                                                                    f"({type(e).__name__}: {e})")
            finally:
                self._fixing = False
            pressed = getattr(feature, "pressed_at", None)
            if (isinstance(pressed, (int, float)) and not isinstance(pressed, bool)
                    and (self._own_keys_at is None or pressed > self._own_keys_at)):
                self._own_keys_at = pressed
                if self._quiet is not None:
                    self._quiet.keys = (now, pressed)

    def _alarm_up(self, fail: bool = False) -> bool:
        """Whether the Lie Detector's alarm is up (the ports'); one that can't be read: `fail`."""
        try:
            return self.ports.alarm.info() is not None
        except Exception:
            return fail

    def _alarm_info(self) -> dict | None:
        """The Lie Detector's alarm record now (the ports'); None: not up, or not read."""
        try:
            return self.ports.alarm.info()
        except Exception:
            return None

    def _took_quit(self, restart: bool = False) -> None:
        """(the lock held: a `ctl stop --quit` posted, `_stop_posted`, or taken by the loop, `_on_quit`) When it was
        taken (the ports' monotonic) and how her last retreat or park had come out then (`_quit_at`, `_quit_since`),
        unless a quit taken before it is still to be answered: its wait is QUIT_WAIT_S from the first (`_on_quit`,
        `_quit_after`), and a park or retreat come out since is the one made or let run for it (`_short_for_the_game`,
        `_left`); nothing yet in the way of her park (`_quit_why`); its watch on the keyboard and mouse from now
        (`_quiet`: someone's last input, the agent's own aside). `restart` (`run --restart`'s): so from now
        (`_restarting`: no wait, no park of its own)."""
        if self._quit_at is None:
            self._quit_at, self._quit_since = self.ports.clock.monotonic(), self.last_outcome
            self._quit_why, self._quit_in_use, self._quit_in_front, self._quit_fronts = None, False, False, 0
            self._quit_size = None
            self._quiet = _Quiet(self.ports.clock.time())
        if restart:
            self._restarting = True

    def _quit_after(self, tickets: list, reply: Reply, more: str = "", since=None) -> None:
        """A `ctl stop --quit`'s tickets (its own, and each stop or park that waits with it) once the park or retreat
        made or let run for it is over (her hunt's stop's park, a park or retreat running as it came, the park after a
        hunt that failed in its stop's wait: `_ended`, `_failed_quit`), `reply` how she came out: answered
        (`_quit_answer`), but where that park came out short for the game not in front (`_short_for_the_game`) with time
        left of the quit's wait (QUIT_WAIT_S from its taking: `_quit_at`), its wait again (`_quitting`, `_quit_tick`:
        the park it left wanted), said, so the agent brings the game back to the front itself at once and she parks
        (the owner's answer 3 of 2026-11-25). The review of 2a30a90b found a park cut short as the console
        the quit was typed in came to the front (one running as it came, the park after a hunt that failed in its stop's
        wait, its own once the person clicked back on the console) answering the quit at once: not parked, paged, the
        agent ended, the minute not waited, and nothing parking her once the game was back. With the Lie Detector come
        (`_lie_holds`: her park or retreat ended by it, her retreat from it, her hunt's stop's wait on it, or its alarm
        up as that ended), not answered but waiting it out (`lie`: the owner's answer 1 of 2026-11-24, `_quit_tick`,
        `_cleared`), the agent halting on it next (its caller's `_go_on`, `_session_over`; its alarm gone before that,
        as at a clear of the agent's own: `_lie_gone`). `run --restart`'s (a ticket's Stop `restart`) never waits
        again: answered at once, the park wanted passed to the new agent, but for the Lie Detector, waited out so; one
        whose new agent won't take her park over now (`_takes_over`), as a quit's. Her hunt over with no park of its own
        as its stop asked none, `run --restart`'s before it was taken as a quit (`_first_after`, `_as_quit`;
        Over.STOPPED, not taken over, no hard stop), its wait from here, as from idle, QUIT_WAIT_S from its taking: she
        parks first by the quit's rule, said."""
        restart = any(getattr(t.cmd, "restart", False) for t in tickets) and self._takes_over(tickets)
        until = None if restart else self._waits_for_the_game(reply)
        first = None  # (her hunt's stop asked no park, the restart's before it was taken as a quit: she parks first)
        if until is None and not restart and self._first_after and not reply.ok:
            self._first_after = False
            end = None if self._quit_at is None else self._quit_at + QUIT_WAIT_S
            if (end is not None and self.ports.clock.monotonic() < end and self._hard is None
                    and (self.last_hunt or {}).get("over") == Over.STOPPED.value and not self._lie_holds()):
                until = first = end
        lie = until is None and self._lie_holds()
        if until is not None or lie:
            with self._lock:
                self._quitting = _QuitWait(list(tickets), float("inf") if lie else until, more, since=since, lie=lie,
                                           restart=restart)
            if first is not None:
                left = max(0.0, first - self.ports.clock.monotonic())
                self.log(f"agent: `{RUN_RESTART}`: her hunt stopped with no park of its own (its stop asked as the "
                         f"`{RUN_RESTART}` under way's, before it was taken as a quit): she parks first by "
                         f"`{CTL_STOP_QUIT}`'s rule, within {left:.0f} s, then the agent ends")
            elif not lie:
                self._waits_again(reply, until)
            return
        self._quit_answer(tickets, reply, more, since)

    def _waits_for_the_game(self, reply: Reply) -> float | None:
        """(a park or retreat made or let run for a `ctl stop --quit` over, `reply` how she came out: `_quit_after`,
        and `_failed` for the park after a hunt that failed in that quit's stop's wait) When the quit's wait for the
        game, which it goes back into, is over (QUIT_WAIT_S from its taking: `_quit_at`), with time left of it and that
        park come out short for the game not in front (`_short_for_the_game`); None: no wait again, it's answered."""
        until = None if self._quit_at is None else self._quit_at + QUIT_WAIT_S
        if until is None or self.ports.clock.monotonic() >= until or not self._short_for_the_game(reply):
            return None
        return until

    def _quit_again(self, wait: _QuitWait, reply: Reply) -> bool:
        """(her park for a `ctl stop --quit` over, its wait's: `_quit_tick`; `reply` how she came out) Whether its wait
        goes on: that park came out short for the game not in front (`_short_for_the_game`) with time left of it
        (`until`): its park no longer running (`parking`), said (`_waits_again`). Not once `run --restart` has made it
        its own (`restart`: the agent's end next, the park wanted passed on)."""
        if (wait.restart or self.ports.clock.monotonic() >= wait.until
                or not self._short_for_the_game(reply)):
            return False
        with self._lock:
            wait.parking = False
        self._waits_again(reply, wait.until, wait.after)
        return True

    def _waits_again(self, reply: Reply, until: float, after: bool = False) -> None:
        """A `ctl stop --quit`'s wait again (`_quit_after`, `_quit_again`), said: the game brought back to the front by
        the agent at once and her park (QUIT_FRONTS; `after`, its wait again after a Lie Detector, QUIT_PARKS_AFTER)."""
        left = max(0.0, until - self.ports.clock.monotonic())
        self.log(f"agent: `{self._who()}`: her park came out short with the game not in front ({reply.said}): "
                 f"{QUIT_PARKS_AFTER if after else QUIT_FRONTS}, within {left:.0f} s, then the agent ends")

    def _short_for_the_game(self, reply: Reply) -> bool:
        """(a park or retreat made or let run for a `ctl stop --quit` over, `reply` how she came out) Whether she isn't
        there for the game not in front: her last outcome a park's or a stop's retreat's come since the quit was taken
        (not `_quit_since`: none made by a takeover's end, nor by her hunt's stop for later), blocked or run, not there,
        and nothing else ended it (a `ctl stop` or a hunt asked, `_park_stopped`, its cancel; a hard stop, its gate; the
        agent's end; the Lie Detector, its alarm up or her retreat from it the last: nothing moves her with it, nor
        after it; a halt), with the game window there now but minimized, behind another window, behind the desktop's
        lock or not known to be in front (the ports'): blocked by it, its plans refused or its looks lost with the game
        behind. Not one that failed with the game in front (her place not sure, a move the mover can't make, a park
        that raised): no other try then; nor with no game window (nothing to park: `_quit_answer`)."""
        out = self.last_outcome
        if reply.ok or out is None or out.there or out is self._quit_since or out.by == LIE_DETECTOR_BY:
            return False
        if out.retreat is None and not out.outcome.startswith("blocked: "):  # (none made: a stop for later, a failure)
            return False
        if out.outcome in ("cancelled", "blocked: cancelled") or self._park_stopped is not None:
            return False
        if self._quit is not None or self._hard is not None or client.stopped() is not None:
            return False
        if self.state is State.HALTED:
            return False
        try:
            if self.ports.alarm.info() is not None:
                return False
            window_port = self.ports.window
            present = window_port.present()
            if present is not True:
                return present is not False
            if window_port.minimized() is not False or window_port.in_front() is not True:
                return True
            desktop = getattr(self.ports, "desktop", None)
            return desktop is not None and desktop.locked() is not False
        except Exception:  # (the ports can't tell: answered as it came out)
            return False

    def _halted_quit(self) -> Reply:
        """(a `ctl stop --quit` halted on what it doesn't wait out: `_on_quit`, `_quit_halted`; the Truth Booth, a hard
        stop's, an error's once lifted for it; never the Lie Detector, waited out and answered at its clear by how her
        retreat or park in that cycle came out, `_quit_lie_over`) Not parked, why nothing moves her in words for an
        agent that's ending (`_halted_said`'s `ending`: no `ctl resume` advice; the review of 2a30a90b found the halt's
        words promising what the ending agent wouldn't do)."""
        return Reply(False, f"not parked: {self._halted_said(ending=True)}")

    def _waiting_not_on_the_game(self) -> str | None:
        """(a `ctl stop --quit`'s wait) What the agent waits on (WAITING) that bringing the game to the front
        doesn't mend, in words: her idle hunter's failed build (`idle_build_failed`: tried again meanwhile,
        BUILD_AGAIN_S apart; the perception service not up yet, say, or a client size her eyes aren't calibrated for,
        which the window fix sets right meanwhile only by its own rules and gate, `_quit_fix`: nobody playing her, say),
        the desktop locked or not known to be unlocked, the Lie Detector's pass dialog seen up (DIALOG_LEFT: nothing
        moves her with it up); None: the game away (minimized, not known to be there or not), or not WAITING. The
        review of S1X-quit found the wait's end saying the game wasn't brought to the front with the game in front all
        along, her build failing."""
        if self.state is not State.WAITING or not self.why:
            return None
        if self.idle_build_failed() is not None and self._build_at == float("-inf"):  # (set right, built at the next
            return SET_LATE                                                         # tick: `build_soon`)
        if self.idle_build_failed() is not None or self.why in (LOCKED, LOCK_UNKNOWN, DIALOG_LEFT):
            return self.why
        return None

    def _quit_over(self, wait: _QuitWait, reply: Reply) -> None:
        """A `ctl stop --quit`'s wait over (`wait`, `_quitting` no more), its tickets answered by how she came out
        (`reply`: `_quit_answer`, what it ran since it was taken known by its `since`)."""
        with self._lock:
            if self._quitting is wait:
                self._quitting = None
            tickets = list(wait.tickets)
        self._quit_answer(tickets, reply, wait.more, wait.since)

    def _quit_answer(self, tickets: list, reply: Reply, more: str = "", since=None) -> None:
        """A `ctl stop --quit`'s end, and of each stop or park that waited with it (`_quit_posted`; one told so at once
        before it keeps that reply, `_with_quit`): `reply`, how she came out (its park's, her hunt's stop's, the park or
        the retreat it let end; with none made, why), `more` its words after it (a hunt asked for while the game was
        away withdrawn). Parked (ok, no park wanted): so. No game running (no game window: her character in no game),
        nothing to park, ok, said, nobody paged (NOTHING_TO_PARK: the review of S1X-quit found a push for nothing at
        such an end, a common one). Not: said plainly, where she is (`_left`: where the park or retreat made for it left
        her, one come since `since`; else where she was) and that nothing watches her until the agent starts again (no
        park of the guard's promised: the guard ends with the agent), with the park its next start wants when one is
        kept for it (`_kept_for_next`: on this game and map, as marker.carried has it; whose, by the guard's mode as
        that start reads it, `_wanted`'s words: off or on alert only, nothing parks her then; the review of 2a30a90b
        found "on this game" said of a park another map's start drops, and the guard's mode not said; kept with a Lie
        Detector's pass dialog not seen gone, its guard's once a look has it not up too, KEPT_WHEN: `_kept_unseen`, the
        audit of S1J and the review of 8b5753a1), in the log and in
        a page as the agent's own go ([alerts] guard, not critical, as the guard's push for a stop's note: whoever typed
        it may have walked away; the agent's shutdown waits for it, agent.main). From then on nothing more of the
        agent's own starts or is sent (`_quit_said`: `stopping`, `_tick`) until its end, which agent.main asks once the
        reply is in. With the Lie Detector's alarm up then (the agent ends with it: a hard stop, the Truth Booth, a halt
        that won't clear by itself, the agent's end by Ctrl+C or the like), its reply, its log and its page say so
        plainly (`_alarm_stays`: the next start halts on it till `clear-alarm`, watching nothing meanwhile, UNWATCHED, a
        park kept for it made only after that), and that nothing watches her until the agent runs with that alarm
        cleared, not until it starts again (the audit of S1Y-ld-quit). `run --restart`'s (a ticket's Stop `restart`: the
        owner's answer (a) of 2026-11-24's third round), not parked: where she is, and the park passed to the new agent,
        which wants it as the next start does (`_wanted`'s words, its guard's once the game is in front and nobody plays
        her), or why none passes (`_unkept`: a hard stop, the Truth Booth), said in its reply and the log, nobody paged
        (the new agent takes her over). One taken as a quit, its new agent not taking her park over (`_first`: the
        owner's answer 2 of 2026-11-25), as a quit's but in its words: not parked, that the new agent won't park her and
        why (WONT_PARK), no park of the next start's promised, paged; parked by a park or retreat since it was taken,
        why she was parked first (FIRST). Each `run --restart`'s ticket among them in its own words (`_own_words`: its
        own why, or, its new agent taking her park over, that another's won't: the review of S1J-restart-park)."""
        restart = any(getattr(ticket.cmd, "restart", False) for ticket in tickets)
        who = RUN_RESTART if restart else self._who()
        first = None if restart else self._first  # (a restart taken as a quit: why the new agent won't park her)
        stays = self._alarm_stays() if self._alarm_up() else ""
        made = False
        if reply.ok and self.wanted_park is None:
            made = first is not None and self.last_outcome is not since  # (her park or retreat since: parked first)
            said = Reply(True, reply.said + more + (f"; {FIRST} ({first})" if made else "")
                         + (f"; {stays}" if stays else ""))
            if stays or made:
                self.log(f"agent: `{who}`: {said.said}")
        elif self._no_game():
            said = Reply(True, NOTHING_TO_PARK + more + (f"; {stays}" if stays else ""))
            self.log(f"agent: `{who}`: {said.said}")
        elif restart:
            unseen = f", {KEPT_WHEN}" if self._kept_unseen() else ""
            when = f"once the game is in front and nobody plays her{unseen}"
            after = (self._wanted(when, next_start=True, restart=True)
                     if self._kept_for_next() else f"no park passes to the new agent ({self._unkept()})")
            text = f"{reply.said}{more}; {self._left(since)}, and {after}" + (f"; {stays}" if stays else "")
            said = Reply(False, text)
            self.log(f"agent: `{who}`: {text} (nobody paged: the new agent takes her over)")
        else:
            left = self._left(since)
            until = "runs with the Lie Detector's alarm cleared" if stays else "starts again"  # (UNWATCHED till then)
            if first is not None:  # (the new agent starts next, and won't park her)
                watch = f"{WONT_PARK} ({first})"
                text = f"{reply.said}{more}; {left}, and {watch}" + (f"; {stays}" if stays else "")
            else:
                watch = f"nothing watches her until it {until}"
                when = "once the game is in front" + (f" {KEPT_WHEN}" if self._kept_unseen() else "")
                text = f"{reply.said}{more}; {left}, and nothing watches her until the agent {until}" + (
                    f" ({self._wanted(when, next_start=True)})" if self._kept_for_next() else
                    "") + (f"; {stays}" if stays else "")
            said = Reply(False, text)
            self.log(f"agent: `{who}`: {text}")
            self._page(QUIT_TITLE, f"`{who}`: {reply.said}. The agent is ending: {left}, and {watch}"
                       + (f"; {stays}" if stays else ""), False, "guard")
        with self._lock:
            if self._quit_said is None:
                self._quit_said = who
        own = first is not None and (made or not said.ok)  # (its clause in the reply: FIRST, or WONT_PARK)
        for ticket in tickets:
            ticket.answer(self._own_words(ticket, said, first) if own else said)

    @staticmethod
    def _own_words(ticket: Ticket, said: Reply, first: str) -> Reply:
        """(`_quit_answer`: a quit parking her first for `run --restart`, `first` why, its clause, FIRST or WONT_PARK,
        in `said`) `said` in `ticket`'s own words where it's a `run --restart`'s taken as a quit (by RUN_RESTART, its
        `wont`): its own why where its own new agent won't take her park over either, or, where it would (another's
        won't: `_first_park`), that another `run --restart`'s new agent won't (FIRST_OTHER, WONT_PARK_OTHER). The review
        of S1J-restart-park found two restarts told the same, each's new agent's alike."""
        cmd = ticket.cmd
        if not (isinstance(cmd, Stop) and cmd.quit and cmd.by == RUN_RESTART) or ticket.wont == first:
            return said
        text = said.said
        for clause, other in ((FIRST, FIRST_OTHER), (WONT_PARK, WONT_PARK_OTHER)):
            if f"; {clause} ({first})" in text or f", and {clause} ({first})" in text:
                mine = f"{clause} ({ticket.wont})" if ticket.wont is not None else f"{other} ({first})"
                text = text.replace(f"{clause} ({first})", mine, 1)
        return dataclasses.replace(said, said=text)

    def _unkept(self) -> str:
        """(`run --restart`'s answer, she isn't parked and no park is kept: `_kept` None) Why none passes to the new
        agent, in words: the hard stop (owner question 73), the Truth Booth (she may be on another map), none wanted, or
        the game's process not known (a park wanted on it alone: marker.wanted)."""
        if client.stopped() is not None or self._hard is not None:
            return "none after a hard stop"
        if self.state is State.HALTED and self.halt is Halt.TRUTH_BOOTH:
            return "none after the Truth Booth: she may be on another map"
        if self.wanted_park is None:
            return "none is wanted"
        return "the game's process isn't known"

    def _alarm_stays(self) -> str:
        """(a `ctl stop --quit` answered with the Lie Detector's alarm up: the agent ends with it) What becomes of it,
        in words (ALARM_STAYS), and of the park kept for the agent's next start, if one is (`_kept_for_next`: made only
        once that alarm is cleared)."""
        return ALARM_STAYS + (f", {STAYS_PARK}" if self._kept_for_next() else "")

    def _left(self, since=None) -> str:
        """Where a `ctl stop --quit` that didn't park her leaves her, in words: where her park or her retreat from the
        Lie Detector left her, when one ran for it (her last outcome, come since `since`, has its record: it drove her,
        or set out to), else where she was (the review of S1X-quit: "she's where she was" after a park or retreat that
        moved her and fell short); but after her retreat from a Lie Detector it waited out with someone's keyboard or
        mouse input seen since its pass dialog's last sighting (`_moved_since`, `_quit_lie_over`), that she may not be
        where it left her (the review of 130aef25 found the reply saying she was, right after its own words that the
        input may have moved her)."""
        out = self.last_outcome
        if out is not None and out is self._moved_since:
            return f"she may not be where her retreat from the Lie Detector left her ({UNMOVED_INPUT})"
        if out is None or out is since or out.retreat is None:
            return "she's where she was"
        return f"she's where her {'retreat from the Lie Detector' if out.by == LIE_DETECTOR_BY else 'park'} left her"

    def _no_game(self) -> bool:
        """Whether no game runs: the ports' window says there's none (no game window); not where it can't be told."""
        try:
            return self.ports.window.present() is False
        except Exception:
            return False

    def _kept_for_next(self) -> bool:
        """Whether the park wanted now is kept for the agent's next start (`_kept`, as the crash marker has it)."""
        return self._kept() is not None

    def _kept(self) -> dict | None:
        """The park wanted now as the crash marker keeps it for the agent's next start (marker.wanted: with the game's
        process it was first wanted on, `wanted_park`'s), or None: none wanted, or none on a game process known (no
        game window as it was wanted, ports that don't tell), no game window now (she's in no game: nothing to park),
        halted on the Truth Booth (she may be on another map, as a session's Truth Booth has it dropping its park: the
        review of S1X-quit found the agent's own kept and wanted by the next start with no `ctl resume --map M`), or
        the hard stop's gate shut (none wanted after a hard stop: owner question 73). A Lie Detector's pass dialog not
        seen gone is kept apart from it (`_dialog_kept`)."""
        want = self.wanted_park
        if (want is None or (self.state is State.HALTED and self.halt is Halt.TRUTH_BOOTH)
                or client.stopped() is not None or self.game_process() is None):
            return None
        return marker.wanted(want, self._wanted_on)

    def _dialog_kept(self) -> dict | None:
        """A Lie Detector's pass dialog not seen gone as the crash marker keeps it for the agent's next start, apart
        from any park wanted (marker.dialog: `dialog`, with the game's process now), where `_kept_unseen` has it so, so
        that start, on the game's same process, holds every park of hers till a look has the dialog not up, whatever
        its map and whether a park is kept (marker.unseen, `_start`: the audit of run J found it kept inside a kept park
        alone, lost with none wanted, another map watched next or a quit answered parked at its bound); None: not so, no
        game window, or with the hard stop's gate shut, once the agent's end found it shut or a hard stop came as it
        ended (`_hard_end`: none after a hard stop, owner question 73, as no park is kept after one)."""
        if self._hard_end or client.stopped() is not None or not self._kept_unseen():
            return None
        return marker.dialog(self.game_process())

    def _kept_unseen(self) -> bool:
        """(the crash marker's pass dialog kept for the agent's next start, or for `run --restart`'s new agent:
        `_dialog_kept`; and a quit's reply's words on the park it keeps, `_quit_answer`, KEPT_WHEN) Whether the agent
        has a Lie Detector's pass dialog not seen gone, so that start holds every park of hers till a look has the
        dialog not up (marker.UNSEEN, `park_unseen`): so at a quit's or a restart's bound, parked or not, or at the
        agent's end in a hunt's wait on it, or after a hunt taken over in its wait to resume with it not seen gone, or
        held so since the agent before ended with it (`_park_unseen`), while no look has had it not up since (as
        `park_unseen` lifts it: `dialog_unsure`, so a hold the agent before kept, a look having had the dialog not up
        since, isn't kept again for want of a park asked in this run; `_taken_waiting`, the review of ac3c5f24), or
        while the agent is halted on a Lie Detector whose cycle isn't over for her moves (`_in_cycle`: its alarm up, its
        clear's settle or its pass dialog's wait under way, whatever ends the agent then: Ctrl+C, the console's close, a
        quit's end that won't clear by itself), or halted so in a hunt's wait on it with its pass dialog not seen gone
        (a session waiting: `_dialog_not_gone`; written at each of that wait's marks, so the agent's death there keeps
        it too, and its resume lets it go: the review of 45c46985 found it written only at a clean end there), the
        dialog maybe up after it at the next start, with a park kept or not.
        The review of 8b5753a1 found the agent's plain end in an idle Lie Detector's pass dialog's wait at 1920x1080
        windowed (where that dialog is never looked at) keeping the park her short retreat left wanted with nothing said
        of the dialog, the next start's guard making it at once into a dialog still up; the audit of run J, nothing kept
        where her retreat had got her there."""
        if self.state is State.HALTED and self.halt is Halt.LIE_DETECTOR and (
                self._in_cycle or (self.session is not None and self._dialog_not_gone() is not None)):
            return True
        return self._park_unseen and self.dialog_unsure() is not None

    def _unkeep(self) -> None:
        """(a hard stop taken once the agent's end was asked: `submit`) No park kept in the crash marker for the agent's
        next start, nor its pass dialog's hold (the loop's end may have written its own already: none after a hard
        stop, owner question 73), the write after any `_mark` under way (`_mark_lock`); none by a Supervisor whose loop
        never started."""
        if self._started is None:
            return
        try:
            with self._mark_lock:
                marker.update(wanted=None, dialog=None)
        except OSError as e:
            self._say_once(("marker", type(e)), f"agent: the crash marker not written ({type(e).__name__}: {e})")

    def _drop_relaunched(self) -> None:
        """(IDLE or WAITING, each tick: `_ready_tick`) The park wanted dropped once the game is another process than the
        one it was first wanted on (`_wanted_on`: the game started again since has her at login or in town, marker.
        same_game), said, and the guard stood down with it (`on_stood_down`, RELAUNCHED: an episode its note set off,
        pending while it couldn't park yet, ended, so only touches or her HP seen after it set it off again; the review
        of 2a30a90b found that episode kept pending with no cause left, its next pass on the new game paging "she's
        being touched" as critical and parking her there); kept while that can't be told (no game window now, ports
        that don't tell, none known as it was wanted). (An episode its touches or her HP set off, no park wanted, the
        guard stands down itself at its next pass: agent.care.GuardFeature._relaunched, by `game_process`.)"""
        on, want = self._wanted_on, self.wanted_park
        if on is None or want is None:
            return
        now = self.game_process()
        if now is not None and not marker.same_game(on, now):
            self.log(f"agent: the park wanted ({want.why}) dropped: the game was started again since: she's at login "
                     "or in town")
            self.wanted_park = None
            self._hook("on_stood_down", RELAUNCHED)

    def game_process(self) -> tuple[int, int | None] | None:
        """The game's process now (the ports' window `process`: its pid and when Windows says it started, a game
        started again being another); None with no game window, where it can't be told, or ports that don't say. (The
        guard's too: the game its episode was set off on, agent.care.GuardFeature.)"""
        ask = getattr(self.ports.window, "process", None)
        try:
            got = None if ask is None else ask()
        except Exception:
            return None
        return None if not got else (got[0], got[1])

    def _on_park(self, ticket: Ticket) -> None:
        """`ctl park`, the loop's: IDLE (or halted on an error), she parks now (the park it leaves wanted said:
        `_said_parked`), but not into a Lie Detector's pass dialog the agent before ended with not seen gone, till
        a look since this agent's start has it not up (`park_unseen`: nothing sent, said, a park wanted, the guard's
        then, unless one is already; halted on an error, that halt kept; the review of 994b93f8 found it made into it,
        and its outcome dropping the hold for the guard's parks after it); WAITING, a park wanted once the game is
        back; else refused, and with the Lie Detector's alarm up (from HALTED(ERROR), which doesn't halt on it, or come
        up in this tick: nothing moves her); a hunt asked for while the game was away withdrawn whichever
        (`_withdrawing`)."""
        by = ticket.cmd.by
        if (refused := self._halt_refusal()) is not None:
            return ticket.answer(self._withdrawing(Reply(False, refused)))
        if self.ports.alarm.info() is not None:
            return ticket.answer(self._withdrawing(Reply(False, ALARM_UP)))
        if self.state is State.WAITING:
            self.wanted_park = WantedPark(f"`{by}` ({self.why})", False, self.ports.clock.time(), by)
            wanted = self._wanted(self._once_back())
            return ticket.answer(self._withdrawing(Reply(False, f"{self.why}: nothing sent; {wanted}")))
        if (held := self.park_unseen()) is not None:
            self.log(f"agent: `{by}`: no park now: {held}")
            if self.state is State.HALTED:  # (an error's, kept: no pass of the guard's halted, `ctl resume` lifting it)
                return ticket.answer(self._withdrawing(Reply(False, f"{held}: nothing sent; {self._halted_said()}")))
            if self.wanted_park is None:
                self.wanted_park = WantedPark(f"`{by}` ({held})", False, self.ports.clock.time(), by)
            wanted = self._wanted(KEPT_ONCE)
            return ticket.answer(self._withdrawing(Reply(False, f"{held}: nothing sent; {wanted}")))
        withdrawn = self._withdraw()  # (before her park: none starts at its end)
        self._park_now(by)
        reply = self._said_parked()
        ticket.answer(dataclasses.replace(reply, said=reply.said + withdrawn))
        self._go_on()

    def _on_resume(self, ticket: Ticket) -> None:
        """`ctl resume [--map M]`: out of HALTED stopped by hand (the hard stop's gate open again: control.client.
        resume_all), on an error, or on the Truth Booth once its alarm is cleared (its map M, she may be on another: her
        idle hunter built for it), the alarm first then IDLE or WAITING (`_settle`: a Lie Detector cycle whose clear the
        agent saw, or a hunt's wait on it, in its settle or its pass dialog's wait as the hard stop came, HALTED on it
        again, the rest of it waited out as before and the park after it wanted at its end as before, `_back_to_cycle`);
        refused on the Lie Detector (it goes on by itself once cleared: the
        alarm up as the agent started, while it's up, by `clear-alarm` alone, ALARM_LEFT, `_left_alarm`); nothing to
        resume otherwise, M not taken (`_nothing_to_resume`: posted outside a halt, it was answered so at once,
        `_resume_posted`)."""
        map_id = ticket.cmd.map_id
        if self.state is not State.HALTED:
            return ticket.answer(self._nothing_to_resume(map_id))
        if self.halt is Halt.LIE_DETECTOR:
            return ticket.answer(Reply(False, f"{ALARM_LEFT}; it goes on by itself once it's cleared"
                                       if self._left_alarm() else
                                       "the Lie Detector alarm is up: it goes on by itself once it's cleared"
                                       if self._cleared_at is None else
                                       f"{self._dialog_why}; it goes on by itself once it's seen gone"
                                       if self._dialog_why is not None else
                                       "the Lie Detector's alarm has cleared: it goes on by itself, shortly"))
        if self.halt is Halt.TRUTH_BOOTH and self.ports.alarm.info() is not None:
            return ticket.answer(Reply(False, "the Truth Booth's alarm is still up: clear it first "
                                              "(`python -m gamelab clear-alarm`)"))
        if map_id and map_id != self.map_id:
            self.map_id = map_id
        if self.hunter is not None and self.hunter_map != self.map_id:
            # (built again for the map, once the game is there)
            dropped, self.hunter, self.hunter_map = self.hunter, None, None
            self._let_go(dropped)
        self._build_at = float("-inf")
        if not self._back_to_cycle() or self._alarm_up(fail=True):  # (back to a cleared cycle a hard stop came in:
            self._no_park_after = None                                # why no park after it kept)
        with self._lock:  # (the hard stop's gate open again: not if another hard stop came since this tick began, the
            if self._hard is None:  # next tick's to halt on, its gate kept)
                client.resume_all()
        self.log(f"agent: resumed from {self.halt.value}" + ("" if not map_id else f", on map {map_id}"))
        self._settle()
        ticket.answer(Reply(True, f"resumed: {self._state_text()}"))

    def _left_alarm(self) -> bool:
        """Whether the Lie Detector's alarm up now is the one up as the agent started (`_left_up`, the agent before's:
        its record, its sighting's `at` alike), which no key player of this agent's clears (one refuses to start with
        it up, and the Keeper holds it: ALARM_LEFT, in `ctl resume`'s words and HALTED's why, `_lie_why`); not one come
        later in its run, after that one's clear and a Truth Booth's `ctl resume`, say, or a hard stop's (the review of
        ce2e65da found `ctl resume` told that only `clear-alarm` clears a later one, its key player up to clear it
        itself). One that can't be read: no."""
        left = self._left_up
        if left is None:
            return False
        info = self._alarm_info()
        if info is None:
            return False
        at = left.get("at")
        return info == left or (at is not None and info.get("at") == at)

    # --- the loop's activities ----------------------------------------------------------------------------------

    def _run(self, activity, command: str) -> Outcome | None:
        """An activity of the loop's own (a park, her retreat from the Lie Detector with no hunt running): its run, then
        its end through the one end handler (`_after`) with a cancel of its own (set by `ctl stop`, a hunt asked, a
        hard stop, the agent's end), what waited on its end answered (`_ended`). How it came out (last_outcome)."""
        self._ran = True
        with self._lock:
            self.command, self._park_stopped = command, None
        self.done = None
        try:
            end = activity.run()
        except client.LieDetectorAlarm as e:
            end = e
        try:
            self._after(end if isinstance(end, (TimeUp, BaseException)) else TimeUp(end), activity, Cancel())
        finally:
            self.ports.notifier.flush(FLUSH_S)
            self._ended()
        return self.last_outcome

    def _park_now(self, by: str, urgent: bool = False) -> Outcome | None:
        """She parks now (ParkActivity: PARK, on her idle hunter), for `by`, its own telemetry first; with no idle
        hunter nothing is sent (blocked, a park wanted)."""
        with self._lock:
            self._park_stopped = None
        if self.hunter is None:
            self._ran = True
            self.done = Done()
            self._came_out(Outcome(False, None, "blocked: no idle hunter to drive her with", 0.0), by, urgent)
            self.log(f"agent: no park for {by}: no idle hunter to drive her with")
            self._ended()
            return self.last_outcome
        self._record(PARK_RECORD)
        return self._run(ParkActivity(self.hunter, by, urgent), by)

    def _ended(self, keep_quits: bool = False) -> list:
        """The running activity over: what waited on its end answered (a stop's, a park's reply), and the guard stood
        down if `ctl stop` stopped a park (`on_stood_down`, on this thread). With a `ctl stop --quit` among them, each
        is answered as it is (`_quit_answer`: the agent ends next, so no park of the guard's is promised to any), by
        how the first quit's says it came out, or, that park come out short for the game not in front with time left of
        the quit's wait, waits with it again (`_quit_after`); `keep_quits` (a hunt that failed:
        `_session_over`), none answered, their tickets returned, for its park after the failure to come first."""
        with self._lock:
            tickets, self._end_tickets = self._end_tickets, []
            stood, self._stood_down = self._stood_down, None
            self._cancel = None
        quit_said = next((said for ticket, said in tickets if getattr(ticket.cmd, "quit", False)), None)
        if quit_said is None:
            for ticket, said in tickets:
                ticket.answer(said())
        elif not keep_quits:
            self._quit_after([ticket for ticket, _ in tickets], quit_said(), since=self._quit_since)
        if stood is not None:
            self._hook("on_stood_down", stood)
        return [ticket for ticket, _ in tickets] if quit_said is not None and keep_quits else []

    def _go_on(self) -> None:
        """After a park of the loop's: the agent's end, nothing more; a hard stop asked meanwhile, HALTED(STOPPED); a
        `ctl stop --quit` answered (`_quit_said`), nothing more: the agent ends next; else `_settle`, as after a park
        (`_parked_on`: not one stopped by hand)."""
        if self._quit is not None:
            return
        if self._hard is not None:
            return self._halt_stopped()
        if self._quit_said is not None:
            return
        self._settle(parked=self._parked_on())

    def _parked_on(self) -> bool:
        """Whether her last park counts as one she was driven through to its end for the Lie Detector's alarm come up
        meanwhile (`_settle`: her retreat from it next, as from PARKING): unless `ctl stop` stopped it by hand
        (`_park_stopped`); a hunt asked for (CTL_HUNT) cancels a park, but she was being driven all the same, and her
        window from the alarm is hers (the hunt then refused with the alarm up)."""
        return self._park_stopped in (None, CTL_HUNT)

    def _settle(self, parked: bool = False, handed: tuple | None = None) -> None:
        """Where the agent goes after an activity or a halt, by one read of the alarm: a hunt's wait on the Lie
        Detector over (`handed`, `_halted`'s cycle: its alarm cleared there, or up at that wait's last read) with the
        alarm gone at this read, HALTED on that cycle, the agent's (`_take_cycle`: as cleared at this read where that
        wait's last read had it up; the review of cf1c4bfc found the alarm read twice, a clear between the session's
        end's read and this one going IDLE, its pass dialog's wait skipped); a Lie Detector cycle it halted on (or a
        hunt's wait on it handed over) cleared and not over yet (`_back_to_cycle`: a hard stop came in its settle or its
        pass dialog's wait, and `ctl resume` now, the alarm down), HALTED on it again, the cycle kept (its record, its
        clear, her retreat in it, why no park after it), so
        the settle, a test never seen and its pass dialog are waited out as before it (`_cleared`: the review of
        S1Z-ld-dialog found `ctl resume` going IDLE in its dialog's wait, a hunt taken then and her keys sent into the
        dialog); else the alarm first (up: HALTED on it, her last retreat's outcome the cycle's; up at the end of a
        park, `parked`, with her last outcome that park's or a stop's retreat, not the Lie Detector's own (come up after
        it was over: the one it ended is followed at once, `_park`): her retreat from it first, `_alarm_came`, as from
        PARKING if it moved her, else as from IDLE, blocked: she wasn't being driven), else IDLE or WAITING by the game
        window (`_ready_tick`; a cycle whose alarm `clear-alarm` cleared in a hard stop among it, no park wanted:
        How the keys get to the game)."""
        info = self.ports.alarm.info()
        if info is None and handed is not None:
            return self._take_cycle(handed)
        if info is None and self._back_to_cycle():
            self._to(State.HALTED, Halt.LIE_DETECTOR, why=self._lie_why(self._dialog_why or ALARM_CLEARED))
            return
        if info is not None:
            out = self.last_outcome
            if parked and out is not None and out.by != LIE_DETECTOR_BY:
                return self._alarm_came(info, parked=out.retreat is not None)
            self._cycle(info, out)
            self._to(State.HALTED, Halt.LIE_DETECTOR, why=self._lie_why(ALARM_UP))
            return
        self._ready_tick()

    def _back_to_cycle(self) -> bool:
        """Whether the agent goes back to the Lie Detector cycle it halted on (`_settle`, `ctl resume` after a hard
        stop): one under way (`_in_cycle`) whose clear it saw (`_cleared_at`: its settle, a test never seen in it or
        its pass dialog's wait under way as the hard stop came; a hunt's wait's, handed over then: `_own_cycle`). One
        the hard stop came in with its alarm up isn't:
        up still, the halt on it again; cleared by `clear-alarm` meanwhile, none wanted after it (How the keys get to
        the game)."""
        return self._in_cycle and self._cleared_at is not None

    def _take_cycle(self, handed: tuple) -> None:
        """(`_settle`, the alarm read gone there: a session over in its wait on the Lie Detector, `_halted`'s
        `_handed`) The cycle the agent's own (`_own_cycle`): HALTED on it, as cleared when the session saw it clear (or
        at that read, where the wait's last read had its alarm up), so `_cleared` waits out RESUME_SETTLE_S from then
        and a test never seen in it (`_unseen_until`, owner question 36), then its pass dialog (`_dialog_holds`: its
        words at once where that's what's left, as the stop's reply has them), before IDLE, as a resume would have."""
        self._own_cycle(handed)
        self._to(State.HALTED, Halt.LIE_DETECTOR, why=self._lie_why(self._dialog_why or ALARM_CLEARED))

    def _own_cycle(self, handed: tuple) -> None:
        """(`_halted`'s `_handed`: a session over in its wait on the Lie Detector, by its own stop or a hard stop, the
        alarm read gone after it: `_take_cycle`, `_session_over`) The cycle the agent's own, as cleared when the session
        saw it clear, or now where its wait's last read had the alarm up: its record, when the wait began, her retreat
        in it (her last outcome), no reason against the park
        after it (a session over unanswered or taken over hands none over), under way (`_in_cycle`), so `_cleared` waits
        out the rest of it, and a hard stop's `ctl resume` comes back to it (`_back_to_cycle`: the review of
        S1Z-ld-dialog's fixes found it lost there, `ctl resume` going IDLE with the dialog not known, her pet tended and
        a hunt taken); its pass dialog's words once its settle and a test never seen in it are over (`_dialog_why`:
        `_dialog_words`, else none, ALARM_CLEARED's)."""
        info, began, cleared = handed
        clock = self.ports.clock
        if cleared is None:  # (its alarm up at its wait's last read, gone at its caller's: cleared then)
            cleared = clock.monotonic()
        unseen = _unseen_until(info, began)
        settled = clock.monotonic() - cleared >= RESUME_SETTLE_S and (unseen is None or clock.time() >= unseen)
        self._no_park_after = None
        self._cycle_info, self._cycle_began, self._cycle_outcome = info, began, self.last_outcome
        self._cleared_at, self._in_cycle = cleared, True
        self._dialog_why = self._dialog_words(cleared) if settled else None

    def _cycle(self, info: dict, outcome: Outcome | None) -> None:
        """A Lie Detector cycle the agent halts on: its record, when it halted (wall time), how her retreat in it came
        out (None: none made); under way from now till `_cleared` ends it (`_in_cycle`)."""
        self._cycle_info, self._cycle_began = info, self.ports.clock.time()
        self._cycle_outcome, self._cleared_at, self._dialog_why = outcome, None, None
        self._in_cycle = True

    def _start_hunt(self, ticket: Ticket) -> None:
        """A hunt session by the ticket's policy (its map 0: the agent's), from IDLE (or halted on an error): refused
        with the Lie Detector's alarm up (from HALTED(ERROR), which doesn't halt on it, or come up in this tick: said,
        the ticket's maybe a hunt asked for while the game was away, its reply given already), or its pass dialog seen
        up (`pass_dialog_up`: WAITING on it otherwise, where a hunt asked waits for its close); the session made
        (`session_for`), then, in one hold of the lock, whether it starts (not withdrawn for its reply's time by
        `_hunt_unanswered`, nor a held one whose stop came first, `_held_posted`: HELD_GONE; neither after a hard stop
        or the agent's end, nor once `run --restart` is posted, `_restarting`: RESTARTING, the review of dae952ff found
        its stop asked as a plain one's, the old agent parking her; nor one taken as a quit, `_first`), the last
        outcome and the park wanted reset, and the
        session known as running, HUNTING, before its build, at once (a stop asked from then on is its, as a hunt's),
        any `ctl stop` queued before it made its (a `ctl stop --quit`'s too) and any other hunt queued dropped (one at a
        time: ONE_HUNT); then the features told (`hunt_began`: the guard afresh), the PC kept awake while it runs, and
        run_session, her start's looks and glances checking the pass dialog with the agent's ports (`_dialog_check` in
        the session's `checks`, which her start's hunter takes before its steps: agent.build.hunter_for; a hunt asked
        with it not known, the game behind, its looks bringing the game forward, ends before her start's keys go into
        it: PassDialogUp, the hunt not started, the review of S1Z-ld-dialog), taken off her hunter at its end. Nothing
        of the agent's is reset for a hunt that doesn't start (the review of C29: a hunt withdrawn
        as its session was made had dropped the park wanted, a Lie Detector's or a crash's, and begun the guard afresh).
        Its reply once its stack is built, with its session's number (`hunt`: the snapshot's last_hunt `n` at its end),
        the ticket's from the hold of the lock that makes it known as running. A hunt asked for while the game was away
        (the ticket `_queued_hunt`) stops being asked in the hold of the lock that makes its session known as running
        (or as it's refused: `_ready_tick`), so a snapshot shows one or the other."""
        self._ran = True
        if ticket.withdrawn:
            return
        if self.ports.alarm.info() is not None:
            self.log(f"agent: the hunt not started: {ALARM_UP}")
            return ticket.answer(Reply(False, ALARM_UP))
        if (up := self.pass_dialog_up()) is not None:  # (come up since this tick's look: WAITING on it next)
            self.log(f"agent: the hunt not started: {up}")
            return ticket.answer(Reply(False, up))
        policy = ticket.cmd.policy
        if not policy.map_id:
            if not self.map_id:
                return ticket.answer(Reply(False, NO_MAP_TO_HUNT))
            policy = dataclasses.replace(policy, map_id=self.map_id)
        if self.session_for is None:
            return ticket.answer(Reply(False, "no hunt: the agent has no way to build one"))
        try:
            session = self.session_for(policy)
        except Exception as e:
            return ticket.answer(Reply(False, f"the hunt didn't start ({type(e).__name__}: {e})"))
        with self._holding():  # (the session and HUNTING at once: `_stop_posted` sees both or neither; said after it)
            if self._hard is not None or self._quit is not None:
                return ticket.answer(Reply(False, "stopped before it started"))
            if ticket.withdrawn:  # (past its reply's time as it was made: its asker told it's withdrawn)
                return
            if self._held_ended(ticket.cmd):  # (its command's stop came first: it never starts)
                return ticket.answer(Reply(False, HELD_GONE))
            if self._restarting or self._first is not None:  # (`run --restart` posted since it was taken, a quit or
                # not: no hunt of the old agent's starts)
                return ticket.answer(Reply(False, self._quitting_words(self._restarting, self._quitting)))
            self.last_outcome = self.wanted_park = self.done = self._park_stopped = None  # (only for one that starts)
            self._stood_for = None
            self.session, self.command, self._session_held = session, CTL_HUNT, getattr(ticket.cmd, "held", None)
            ticket.hunt = self.hunts + 1  # (its number: the sessions run one at a time, counted as each is over)
            if self._queued_hunt is ticket:  # (asked no more as it's known as running: the snapshot sees one)
                self._queued_hunt = None
            kept: deque[Ticket] = deque()
            for queued in self._queue:  # (a stop asked before the session was known: it stops this hunt; never
                if isinstance(queued.cmd, Stop) and not queued.cmd.now:  # `run --restart`'s, which none starts after)
                    session.stop.ask(queued.cmd.by)
                    self._end_tickets.append((queued, self._said_hunt_quit if queued.cmd.quit else
                                              self._said_hunt_stopped))
                elif isinstance(queued.cmd, Hunt):  # (asked for again before this one started: one at a time)
                    queued.answer(Reply(False, ONE_HUNT))
                elif isinstance(queued.cmd, Resume):  # (posted halted, this hunt taken first: no halt left for it,
                    queued.answer(Reply(queued.cmd.map_id is None, RESUME_HUNTED))  # never kept for one after it)
                else:
                    kept.append(queued)
            self._queue = kept
            self._released = None  # (a hunt queued that lifted the front's hold: started, it stays lifted)
            self._to(State.HUNTING, activity=SEGMENT)
        if (held := self.front.release()) is not None:  # (a hunt asked for: the game brought forward for it again)
            self.log(f"agent: a hunt asked for: the game may be brought to the front again (it wasn't since {held})")
        if getattr(self.ports, "dialog", None) is not None:  # (her start's looks and glances check the pass dialog,
            session.checks.append(self._dialog_check)        # its steps' keys never going into it: agent.build)
        self._hook("hunt_began")
        self._awake(True)
        error = None
        try:
            self.run_session(session, between=self._drain, started=lambda: self._hunt_started(ticket, session),
                             on_build=self._hunt_built, alarmed=lambda: self._hunt_alarmed(ticket, session))
        except Exception as e:
            error = e
        finally:
            self._awake(False)
            with self._lock:  # (how it ended known as it's no longer running: `ctl hunt --wait` sees one or the other;
                # its held stop reaches what the agent does after it: `_ended_held`)
                self._ended_held = self._session_held
                self.session, self._session_held = None, None
                self.hunts += 1
                self.last_hunt = {"n": self.hunts, "over": None if session.over is None else session.over.value,
                                  "exit": hunt_exit(session, error)}
            senses = getattr(session.hunter, "senses", None)
            for hooks, hook in ((getattr(senses, "waits", None), self._hunt_waits),
                                (getattr(senses, "listeners", None), self._hunt_saw),
                                (getattr(senses, "checks", None), self._dialog_check),
                                (getattr(senses, "glance_checks", None), self._dialog_check)):
                if hooks is not None and hook in hooks:
                    hooks.remove(hook)
        try:
            self._session_over(ticket, session, error)
        finally:
            with self._lock:
                self._ended_held = None

    def _hunt_started(self, ticket: Ticket, session: HuntSession) -> None:
        """A session's stack built at its start (its hunter the features' already: `_hunt_built`): its reply (none
        again once it has one: the Lie Detector's, `_hunt_alarmed`)."""
        policy = session.policy
        ticket.answer(Reply(True, f"hunting on map {policy.map_id} "
                                  + ("until stopped" if policy.minutes is None else f"for {policy.minutes:g} min"),
                            hunt=ticket.hunt))

    def _hunt_alarmed(self, ticket: Ticket, session: HuntSession) -> None:
        """The Lie Detector's alarm come as a session's stack was built at its start (run_session's `alarmed`): its
        reply then, not once its reply's time is out (the hunt stands, its number with it: `ctl hunt --wait` and `tour
        --loop` follow it as taken; `run --hunt`, which follows no reply, has it go on the same): it starts once the Lie
        Detector is answered, from scratch, at a clear a resume would take, or, with resume off, none follows it (the
        session over once it's answered: the Lie Detector's exit, LIE_DETECTOR_EXIT)."""
        if session.policy.resume:
            said = (f"{START_ALARMED}: the hunt starts once it's answered, from scratch, as a hunt resumes after one "
                    "(her time halted counted)")
        else:
            said = f"{START_ALARMED}: no resume after it (resume off): the hunt is over once it's answered"
        ticket.answer(Reply(session.policy.resume, said, hunt=ticket.hunt))

    def _hunt_built(self, hunter) -> None:
        """(run_session's `on_build`) A session's stack built, at its start or afresh at a resume: its hunter the
        features' (`_care`: no Vitals of its own, the one PetCare its pet's, the one Vitals drained at its looks), and
        her looks watched for her hunt standing still (`_hunt_waits`: the desktop locked, the game away; `_hunt_saw`: no
        more), each hook once."""
        self._care(hunter)
        senses = getattr(hunter, "senses", None)
        for hooks, hook in ((getattr(senses, "waits", None), self._hunt_waits),
                            (getattr(senses, "listeners", None), self._hunt_saw)):
            if hooks is not None and hook not in hooks:
                hooks.append(hook)

    def _session_over(self, ticket: Ticket, session: HuntSession, error: Exception | None) -> None:
        """A session over (or raised): its hunter her idle hunter now, on its map; what waited on its end answered; then
        by how it ended: the agent's end, nothing (but over in its wait on the Lie Detector, `_handed`, its pass dialog
        not seen gone, `_dialog_not_gone`, that dialog kept for the next start, `_park_unseen`: the audit of run J found
        none kept with no park wanted); a hard stop, HALTED(STOPPED); the game gone, WAITING (no park); its
        start failed, said (no page), IDLE (a Lie Detector as it was built is no failure: one during the hunt,
        run_session); a resume's build failed (the owner's answer 5 of 2026-11-19: its stack built afresh after a Lie
        Detector), or its start's again after a Lie Detector at its start (the owner's answer 3 of 2026-11-22), said and
        paged critical unless a stop was asked ("the hunt didn't resume"), then as after a failed start (no park of the
        agent's own: one her retreat left wanted is the guard's); any other failure, `_failed`; the Truth Booth,
        HALTED(TRUTH_BOOTH); over in its wait on the Lie Detector with its alarm gone at the agent's settle's one read
        of it, HALTED on it till what a resume would have waited is over (`_settle`, `_take_cycle`), and so after a hard
        stop's `ctl resume` where a hard stop ended it there with the alarm read gone then (the cycle kept,
        `_own_cycle`, the alarm down: `_back_to_cycle`; with no park after it where that wait was taken over as the
        hard stop came, TAKEN_NO_PARK, the takeover's rule: the review of 43363950 found one wanted at its clear);
        the Lie Detector unanswered,
        HALTED on it with no park wanted at its clear; taken over (the game sent behind too often while she hunted, or
        in its resume's wait after a Lie Detector: the person's), no retreat of the loop's own and no park wanted at an
        alarm's clear, its cycle not the agent's (none handed over: `_taken_waiting`, every park of hers held for a look
        at its pass dialog where it left that dialog not seen gone, `_park_unseen`), HALTED on the alarm if it's up,
        else IDLE or WAITING, the front held till `ctl hunt`; else the alarm first (up at the end of her last park, her
        retreat from it), then IDLE or WAITING. All of it is still its hunt's for a held stop (`_ended_held`: none of
        the agent's own begins once it has come, one running stopped where she is). A `ctl stop --quit` asked of it is
        answered at its end (`_ended`), then nothing more (the agent ends next: `_quit_said`), but for a hunt that
        failed: answered once the park after the failure is over (`_failed_quit`). The cycle its wait hands over
        (`_handed`) is read by the replies given at its end too (`_said_wait_stopped`); one whose clear its wait didn't
        see, its alarm up at its last read (a stop's end in its wait), is the agent's, cleared then, wherever the one
        read that decides has the alarm gone (`_settle`'s; the hard stop's own, below), else the alarm's halt
        `_settle`'s as ever: the minor of run I's hand-off found a clear in that instant going IDLE, its pass dialog's
        wait skipped, and the review of cf1c4bfc a clear between two reads of it here doing so still."""
        over = session.over
        handed = self._handed
        if not ticket.answered:
            ticket.answer(Reply(False, f"the hunt didn't start ({type(error).__name__}: {error})" if error else
                                f"the hunt ended before it started ({over.value if over else 'not over'})"))
        if session.hunter is not None:
            self.map_id = session.policy.map_id
            self._adopt(session.hunter, self.map_id)
            self._recording = SEGMENT  # (its telemetry the last segment's)
        try:
            kept = self._ended(keep_quits=error is not None and over not in (Over.GAME_GONE, Over.BUILD_FAILED))
        finally:
            self._handed = None
        if kept:
            return self._failed_quit(session, error, kept)
        if self._quit is not None:  # (the agent's end in its wait on the Lie Detector, its pass dialog not seen gone:
            if handed is not None and self._dialog_not_gone() is not None:  # kept for the next start, `_kept_unseen`)
                self._park_unseen = True
            return
        if self._hard is not None or session.stop.now:
            if handed is not None and not self._alarm_up(fail=True):  # (its wait's cycle, cleared, at this one read
                self._own_cycle(handed)  # where its wait's last read had it up: kept, for `ctl resume` to go back to
                if self.front.taken is not None:  # it, `_back_to_cycle`; taken over in that wait as the hard stop came,
                    self._no_park_after = TAKEN_NO_PARK  # no park after it all the same: the review of 43363950)
            return self._halt_stopped(session.stop.by)
        if self._quit_said is not None:
            return
        if error is not None:
            if over is Over.GAME_GONE:
                self.log("agent: the game window gone for a minute: the hunt is over, no park")
                return self._settle()
            if over is Over.BUILD_FAILED and (session.segments or session.resumes):  # (a resume's build, or its
                # start's again after a Lie Detector at its start: paged, she isn't moved by it)
                self.log(f"agent: the hunt didn't resume after the Lie Detector ({type(error).__name__}: {error})")
                if not session.stop.asked():
                    self._page("MapleStory: the hunt didn't resume", "the hunt didn't resume after the Lie Detector: "
                               f"{type(error).__name__}: {error}", True, "hunt_stop")
                return self._settle()
            if over is Over.BUILD_FAILED:
                self.log(f"agent: the hunt didn't start ({type(error).__name__}: {error})")
                return self._settle()
            return self._failed(session, error)
        if over is Over.TRUTH_BOOTH:
            self._to(State.HALTED, Halt.TRUTH_BOOTH, why="the Truth Booth: clear the alarm, then `ctl resume --map M`")
            return
        if over is Over.TAKEN_OVER:  # (the person's: no retreat of the loop's, no park wanted at an alarm's clear)
            self._no_park_after = TAKEN_NO_PARK
            return self._settle()
        self._no_park_after = UNANSWERED_NO_PARK if over is Over.UNANSWERED else None
        self._settle(parked=self._parked_on(), handed=handed)  # (its wait's cycle the agent's where its one read of
        # the alarm has it gone, `_take_cycle`; else the alarm's halt)

    def _failed_quit(self, session: HuntSession, error: Exception, kept: list) -> None:
        """A hunt that failed with a `ctl stop --quit` asked of it (`kept`: its tickets, and each stop's that waited
        with it): the failure as any (`_failed`: said, paged, her park after it, urgent), unless the agent's end has
        come, or a hard stop (HALTED(STOPPED)); then their reply, how that park came out (`_quit_answer`: she parks
        before the agent ends whenever she can be parked), or, blocked or cut short by the game not in front (the
        console the quit was typed in, as her hunt's stop waited for the game) with time left of the quit's wait, the
        quit's wait again, its park once the game is back in front (`_quit_after`): no halt for it, a failure in her
        perception or her navigator's too (`_failed`'s `quitting`: the review of S1X-quit found that halt answering the
        quit at once, the rest of its wait not waited and the agent ended with her not parked)."""
        try:
            if self._quit is not None:
                return
            if self._hard is not None or session.stop.now:
                return self._halt_stopped(session.stop.by)
            self._failed(session, error, quitting=True)
        finally:
            self._quit_after(kept, self._said_outcome(), since=self._quit_since)

    def _failed(self, session: HuntSession, error: Exception, quitting: bool = False) -> None:
        """A hunt that failed (Over.ERROR): said with its traceback, paged ("she's parking"), she parks at once (urgent:
        a park wanted urgently if she isn't there); a second failure, the park not getting her there after a failure in
        her perception or her navigator, halts the agent (HALTED(ERROR), paged: "She can't park"), else IDLE or WAITING.
        Not a second failure: her park stopped by hand (`ctl stop`, a hunt asked: stood down, as any park they stop;
        `tour --loop`'s end, its held stop: not stood down, the park left wanted, `_held_posted`), or never begun for
        that stop come as it was to begin (`_to`), or cut short by the Lie Detector's alarm (the alarm first: `_go_on`,
        her retreat from it), nor, `quitting` (a `ctl stop --quit` waiting on it: `_failed_quit`), one that came out
        short for the game not in front with time left of the quit's wait (`_waits_for_the_game`: said, that wait goes
        on next, and she parks once the game is in front). A held hunt whose stop has come (`_held_came`: asked as it
        ran, a look failing before one read it, or since its end) has no park of the agent's own: said and paged with
        where she is ("she stays where she is"), a park wanted urgently, the guard's, no halt (the review of S1T-agent
        found the failure's park driven after `tour --loop`'s end). So too with `run --restart` taken (`_restarting`:
        no park of the agent's own, the urgent park wanted passed to the new agent)."""
        end = session.segments[-1].end if session.segments else None
        where = end.where if isinstance(end, Failed) else "other"
        self.log(f"agent: the hunt failed ({where}): "
                 + "".join(traceback.format_exception(type(error), error, error.__traceback__)).rstrip())
        if self._held_came() or self._restarting:  # (nothing of the agent's own for it: the park the guard's)
            by = RUN_RESTART if self._restarting else HELD_BY
            whose = ("the park passed to the new agent" if self._restarting else self._wanted(""))
            self.log(f"agent: no park after the failure ({by}): she stays where she is")
            self.done = Done()
            self._came_out(Outcome(False, None, f"blocked: {by}: no park of the agent's own", 0.0), FAILURE_BY,
                           urgent=True)
            self._page("MapleStory: the hunt failed", f"the hunt failed: {type(error).__name__}: {error}; she stays "
                                                      f"where she is ({by}: {whose})", True, "hunt_stop")
            return self._go_on()
        self._page("MapleStory: the hunt failed", f"the hunt failed: {type(error).__name__}: {error}; she's parking",
                   True, "hunt_stop")
        out = self._park_now(FAILURE_BY, urgent=True)
        if self.stopping():
            return self._go_on()
        if self._park_stopped is not None:
            self.log(f"agent: her park after the failure stopped by hand ({self._park_stopped}): no halt")
            return self._go_on()
        if self._held_came():  # (its held stop come as her park was to begin: never begun, `_to`)
            self.log(f"agent: her park after the failure never begun ({HELD_BY}): no halt")
            return self._go_on()
        if self.ports.alarm.info() is not None:  # (the alarm first, whatever came of her park)
            return self._go_on()
        if (out is None or not out.there) and where in ("perception", "navigator"):
            if quitting and self._waits_for_the_game(self._said_outcome()) is not None:
                self.log("agent: her park after the failure came out short with the game not in front: no halt, "
                         f"`{self._who()}` waits for the game again")
                return self._go_on()
            said = "not parked" if out is None else out.said()
            self._to(State.HALTED, Halt.ERROR, why=f"the hunt failed ({where}) and she couldn't park: `ctl resume`")
            self._page("MapleStory: she can't park", f"She can't park: {said}", True, "park")
            return
        self._go_on()

    def _halt_stopped(self, by: str | None = None) -> None:
        """A hard stop: HALTED(STOPPED), where nothing is sent until `ctl resume` (a park asked for dropped; a hunt
        asked for while the game was away too, as by any halt: `_to`; and the park wanted, whatever left it, a crash, a
        retreat or park the hard stop cut: none for the guard to make after it, owner question 73; but a Lie Detector
        cycle it came in once its clear was seen, the agent's or a hunt's wait's, is kept: `ctl resume` with its alarm
        down goes back to it, `_back_to_cycle`, and at its end the park after it is wanted as it would have been, owner
        question 74's, none where that cycle wanted none), the guard stood down as for a park stopped by `ctl stop`
        (`on_stood_down`: an episode of its own left pending, the game away or the player down as it took that park
        wanted, ended, so after `ctl resume` only touches or her HP set it off again: the audit of S1 found it parking
        her then on that episode alone, paged as "she's being touched"); its
        replies, and a `ctl stop --quit` waiting for the game's, no park made (`_quit_answer`: the agent ends next).
        The hard stop let go of and HALTED(STOPPED) in one hold of the lock (an RLock: `_to` takes it again), so a `ctl
        resume` sees one or the other, the hard stop asked or the halt, and is queued for the loop either way
        (`_resume_posted`): the review of S1W-audit found one landing between two holds answered "nothing to resume
        (hunting)", its key player unheld while the agent ended HALTED(STOPPED). Its words, telemetry event and crash
        marker come once that hold is let go (`_holding`)."""
        with self._holding():
            by = self._hard or by or "a hard stop"
            self._hard = None
            tickets, self._hard_tickets = self._hard_tickets, []
            self._park_wanted = self.wanted_park = None
            self.command = by
            wait, self._quitting = self._quitting, None
            waited = [] if wait is None else list(wait.tickets)
            self._to(State.HALTED, Halt.STOPPED, why=f"stopped by {by}: nothing is sent until `ctl resume`")
        self._hook("on_stood_down", by)
        for ticket in tickets:
            ticket.answer(Reply(True, f"stopped ({by}): every plan cut, she stays where she is; nothing is sent until "
                                      "`ctl resume`"))
        if wait is not None:
            self._quit_answer(waited, Reply(False, f"not parked: stopped by {by}: every plan cut"), wait.more,
                              wait.since)

    def _broke(self, error: Exception) -> None:
        """What failed in the loop's own machinery: its traceback said once a kind (a failure at every tick says it
        once), then halted: from a state that isn't, HALTED(ERROR) (again after a `ctl resume`, as often as it fails);
        halted already, its halt kept, none lifted by a failure (the hard stop's hold, the Lie Detector's and the Truth
        Booth's waits: HALTED(ERROR) would take a hunt and a park). Paged once a halt it fails in (`_broke_told`, afresh
        at each change of state), with where that leaves the agent."""
        self._say_once(("broke", type(error)), "agent: its loop failed: " + "".join(
            traceback.format_exception(type(error), error, error.__traceback__)).rstrip())
        try:
            if self.state is not State.HALTED:
                self._to(State.HALTED, Halt.ERROR, why=f"its loop failed ({type(error).__name__}: {error}): "
                                                       "`ctl resume`")
            if not self._broke_told:
                self._broke_told = True
                self._page("MapleStory: the agent failed", f"the agent's loop failed: {type(error).__name__}: {error}; "
                                                           f"{self._state_text()}", True, "hunt_stop")
        except Exception as e:
            self.log(f"agent: its halt failed too ({type(e).__name__}: {e})")

    def _end(self) -> None:
        """The loop's end: what still waits answered (the agent is stopping; a `ctl stop --quit`'s, waiting for the game
        or not taken yet, not parked: `_quit_answer`), no park left wanted with the hard stop's gate shut, nor a pass
        dialog's hold kept (`_hard_end`: one asked as the agent ends, none for its next start either, owner question
        73), the hard stop's gate open again (the agent's end: nothing of the loop's sends after it) and its own gate on
        bringing the game forward dropped, the crash marker written as it's left (the park still wanted with it, and a
        pass dialog not seen gone, for the next start: `_mark`), the PC let sleep again, the pass dialog's perception
        client let go of (the ports' `dialog.close`: LivePorts')."""
        with self._lock:
            wait, self._quitting = self._quitting, None
            tickets = [*self._queue, *self._hard_tickets, *(t for t, _ in self._end_tickets),
                       *([] if wait is None else wait.tickets)]
            self._queue.clear()
            self._hard_tickets, self._end_tickets = [], []
            why = self._quit or "its loop ended"
            if client.stopped() is not None:
                self.wanted_park, self._hard_end = None, True
        quits = [t for t in tickets if getattr(t.cmd, "quit", False) or (wait is not None and t in wait.tickets)]
        if quits:
            self._quit_answer(quits, Reply(False, f"not parked: the agent is stopping ({why})"),
                              "" if wait is None else wait.more, self.last_outcome if wait is None else wait.since)
        client.resume_all()
        window.set_front_gate(None)
        for ticket in tickets:
            ticket.answer(Reply(False, f"the agent is stopping ({why})"))
        try:
            if self._started is not None:
                self._mark()
            self._awake(False)
            close = getattr(getattr(self.ports, "dialog", None), "close", None)
            if close is not None:  # (the pass dialog's perception client let go of: LivePorts')
                try:
                    close()
                except Exception as e:
                    self.log(f"agent: the pass dialog's perception client not closed ({type(e).__name__}: {e})")
        finally:
            with self._lock:
                self._looping = False

    # --- the loop's states, said and marked ---------------------------------------------------------------------

    def _to(self, state: State, halt: Halt | None = None, why: str | None = None, *, cancel: Cancel | None = None,
            activity: str | None = None, force: bool = False, park: bool = False) -> None:
        """The agent's state now (`why` it waits or is halted, in words; `cancel` the running retreat's or park's;
        `activity` what runs, its telemetry name). A cancel taken after a hard stop or the agent's end was asked
        (`stopping`: a `ctl stop --quit` answered too) is set at once: what it ends sends nothing; so is one taken after
        a hunt's end (`_session_over`: the park after its
        failure, her retreat from the Lie Detector at its end) once its held stop has come (`_held_came`: nothing more
        of the agent's own begins for it, the stop come between `_failed`'s look at it and its park's start too); and,
        `park` (a park's, `_park`: not a stop's retreat), one taken once no park of the agent's own may begin
        (`_park_unasked`: `run --restart` taken, or the session's stop asking none). Any halt drops a hunt asked for
        while the game was away (DROPPED, said: it never starts on its own after a Lie
        Detector, the Truth Booth, an error or the hard stop; the front's hold its queueing lifted put back:
        `_put_back`). In the loop only, a change (`force`: the first) is said,
        its telemetry event emitted ("agent") and the crash marker written; run_once and run_session alone change
        nothing else. All of that (`_tell`) comes after the lock is let go: at once, or, made in a hold of the lock
        `_holding` took, once that hold is let go."""
        with self._lock:
            was = (self.state, self.halt, self.why)
            self.state, self.halt, self.why, self._cancel, self.activity = state, halt, why, cancel, activity
            if cancel is not None and (self.stopping() is not None or self._held_came()
                                       or (park and self._park_unasked())):
                cancel.set()
            if (state, halt) != was[:2]:
                self._broke_told = False
            dropped = self._queued_hunt if state is State.HALTED else None
            if dropped is not None:
                self._queued_hunt = None
            said = self._looping and (force or (state, halt, why) != was)
            told = (dropped, self._state_text() if said else None, state, halt, why)
            if self._told is not None:  # (in a hold of `_holding`'s: told once it's let go)
                self._told.append(told)
                return
        self._tell(*told)

    def _park_unasked(self) -> bool:
        """(the lock held: a park of the agent's own or a session's time up's taking its cancel, `_to`'s `park`) Whether
        it may begin no more: `run --restart` taken (`_restarting`: no park of the old agent's own after it), or the
        running session's stop asking none (agent.session.Stop.parks: `run --restart`'s, a held stop's), asked after
        `_segment` had looked at it for her time up. Taken in the hold of the lock in which a command posted takes the
        state, so one posted as her park was about to begin either sees it PARKING (moving her: it goes on, a restart
        letting it end) or has it begin with its cancel set (nothing sent): the review of S1Z-quit-now found a restart
        posted in between let the old agent's park run whole after it."""
        if self._restarting:
            return True
        session = self.session if self.session is not None else self._hunting
        return session is not None and session.stop.asked() and not session.stop.parks

    @contextlib.contextmanager
    def _holding(self):
        """The lock held for a change of state made in one step with others (`_start_hunt`'s session known as running
        and HUNTING, `_halted`'s resume and HUNTING, `_halt_stopped`'s hard stop let go of and HALTED(STOPPED)), what
        each `_to` in it would say (`_tell`: its line, which `run --foreground` prints in the console, its telemetry
        event, the crash marker, a hunt asked for that it drops put back) kept till the hold is let go, then told in
        turn: a console that stalls then (a QuickEdit selection, Ctrl+S) holds up nothing that waits on the lock, every
        `submit` (a hard stop's, `ctl status`'s snapshot) and `shutdown` (the review of S1X-start-ld). One inside
        another's is told as the outer is let go."""
        told: list = []
        outer = None
        try:
            with self._lock:
                outer = self._told
                if outer is None:
                    self._told = told
                try:
                    yield
                finally:
                    if outer is None:
                        self._told = None
        finally:
            if outer is None:
                for each in told:
                    self._tell(*each)

    def _tell(self, dropped: Ticket | None, text: str | None, state: State, halt: Halt | None,
              why: str | None) -> None:
        """(`_to`'s, with the lock let go) A hunt asked for that its halt dropped put back (DROPPED, said: `_put_back`),
        and its state's words said (`text`; None: nothing said), its telemetry event ("agent") and the crash marker
        written."""
        if dropped is not None:
            self.log(f"agent: {DROPPED}")
            self._put_back(dropped)
        if text is not None:
            self.log(f"agent: {text}")
            telemetry.emit("event", kind="agent", text=text, state=state.value,
                           halt=None if halt is None else halt.value, why=why)
            self._mark()

    def _state_text(self) -> str:
        state = self.state
        text = state.value if state is not None else "not started"
        if self.halt is not None:
            text += f" ({self.halt.value})"
        return text + (f": {self.why}" if self.why else "")

    def _mark(self) -> None:
        """The crash marker written (agent.marker): the process, the state, what runs and who asked, the map, the park
        wanted now as it's kept for the agent's next start (`wanted`: `_kept`, with the game's process it was first
        wanted on; none with no game window then, halted on the Truth Booth, or with the hard stop's gate shut), which
        that start after a clean end wants again on that same process and map (`_start`: marker.carried), and, apart
        from it, a Lie Detector's pass dialog not seen gone (`dialog`: `_dialog_kept`, with the game's process now),
        for which that start on that same process holds every park of hers (`_start`: marker.unseen); one write at a
        time with `_unkeep`'s (`_mark_lock`)."""
        try:
            with self._mark_lock:
                marker.update(pid=self._pid, created=self._created, started=self._started, state=self.state.value,
                              halt=None if self.halt is None else self.halt.value, activity=self.activity,
                              command=self.command, map=self._map_now(), t=self.ports.clock.time(),
                              wanted=self._kept(), dialog=self._dialog_kept())
        except OSError as e:
            self._say_once(("marker", type(e)), f"agent: the crash marker not written ({type(e).__name__}: {e})")

    def _map_now(self) -> int | None:
        session = self.session
        return session.policy.map_id if session is not None else self.map_id

    def _awake(self, on: bool) -> None:
        """(the loop's) The PC kept awake while a session runs, or let sleep again (the ports' desktop: for this
        thread), Windows asked on a change alone; not taken, said once."""
        desktop = getattr(self.ports, "desktop", None)
        if not self._looping or desktop is None or on is self._kept_awake:
            return
        self._kept_awake = on
        try:
            took = desktop.keep_awake(on)
        except Exception as e:
            took = False
            self.log(f"agent: keep awake ({on}) failed ({type(e).__name__}: {e})")
        if not took:
            self._say_once(("awake", on), f"agent: Windows didn't take {'keeping the PC awake' if on else 'its sleep'}")

    def _record(self, name: str) -> None:
        """(the loop's) Its own telemetry file for what starts now (`telemetry`: an idle stretch, a park)."""
        self._recording = name
        if self.telemetry is None or not self._looping:
            return
        try:
            self.telemetry(name, self._map_now())
        except Exception as e:
            self._say_once(("telemetry", type(e)), f"agent: telemetry not recorded ({type(e).__name__}: {e})")

    def _page(self, title: str, text: str, critical: bool, kind: str) -> None:
        """A page of the agent's own (the notifier's thread), said; a page lost is said and stops nothing."""
        self.log(f"agent: page: {title}: {text}")
        try:
            self.ports.notifier.page(title, text, critical, kind)
        except Exception as e:
            self.log(f"page: not sent ({type(e).__name__}: {e}): {title}")

    def _guard_mode(self) -> str | None:
        """The guard's mode as lab/settings.toml has it now (None: can't be read)."""
        try:
            return (self.settings or settings_file.current)().guard.mode
        except Exception:
            return None

    def _next_guard_mode(self) -> str | None:
        """The guard's mode as the agent's next start reads it: lab/settings.toml's [guard] mode, not this run's `run
        --guard` over it (agent.host.GuardOver's `file`: this run's alone); None: can't be read."""
        read = getattr(self.settings, "file", None) or self.settings or settings_file.current
        try:
            return read().guard.mode
        except Exception:
            return None

    def _say_once(self, key, line: str) -> None:
        if key not in self._said:
            self._said.add(key)
            self.log(line)


def _no_park_stop(session: HuntSession) -> StopAsked:
    """(a session's stop that asks no park: `_segment`, `_held_before`) How its hunt ended, a StopAsked with no park of
    the agent's own: `run --restart`'s (its stop asked by RUN_RESTART: the park wanted passed to the new agent), else a
    held stop's (`tour --loop`'s end: the guard's)."""
    return StopAsked(restart=True) if session.stop.by == RUN_RESTART else StopAsked(held=True)


def _quit_only(ticket: Ticket) -> None:
    """A `run --restart`'s ticket (Stop's `restart`) made a quit's, its `restart` dropped (Supervisor._as_quit,
    `_takes_over`: she parks first by the quit's rule); any other left as it is."""
    cmd = ticket.cmd
    if isinstance(cmd, Stop) and cmd.restart:
        ticket.cmd = dataclasses.replace(cmd, restart=False)


def _whose(out: Outcome) -> str:
    """(a `ctl stop --quit`'s reply with her there after the Lie Detector it waited out: `_quit_lie_over`,
    `_said_wait_quit`) What got her there, in words before how it came out: her retreat from the Lie Detector, or nothing
    for a park (its words say it)."""
    return "her retreat from the Lie Detector: " if out.by == LIE_DETECTOR_BY else ""


def _for_good(why: str | None) -> bool:
    """(a `ctl stop --quit`'s wait: `_quit_not_front`, `_size_rule`, `_on_quit`) Whether its why holds her park on the
    Lie Detector's pass dialog whatever is done in its wait but setting the client right, the look her park waits for
    not coming there (`_park_held`: FRONT_UNSEEN after the agent's own bring-forward, KEPT_UNSEEN after a park the agent
    before kept with that dialog not seen gone, TAKEN_UNSEEN after a hunt taken over in its wait to resume with it not
    seen gone), no quiet lifting it."""
    return why is not None and why.startswith((FRONT_UNSEEN_HEAD, KEPT_UNSEEN, TAKEN_UNSEEN))


def _test_seen(info: dict | None) -> str | None:
    """The test seen in the Lie Detector's cycle whose alarm record is `info` (its `forms`, as the player's watchdog
    adds each form it sees), by the spotter's name, or None: none (no record). A form that isn't a warning
    (control.alarm.WARNING_LEAD_S) is one, the countdown only when the cycle wasn't first seen as its box, which the
    spotter names the same; the Truth Booth too."""
    info = info or {}
    first = info.get("seen_first") or info.get("form")
    forms = set(info.get("forms") or ())
    if first == "countdown box":
        forms.discard("countdown")
    tests = sorted(forms - set(alarm.WARNING_LEAD_S))
    return tests[0] if tests else None


def _unseen_until(info: dict | None, began_wall: float) -> float | None:
    """(owner question 36) When a cleared cycle may be resumed at the soonest (wall time), its test never seen in it:
    its sighting (`at`; the wait's start if it isn't known) and its warning's lead (control.alarm.WARNING_LEAD_S, by
    the form seen first; the longest if that isn't known) and UNSEEN_TEST_S more. None once a test was seen in it
    (`_test_seen`)."""
    info = info or {}
    first = info.get("seen_first") or info.get("form")
    if _test_seen(info) is not None:
        return None
    at = info.get("at")
    at = at if isinstance(at, (int, float)) else began_wall
    return at + alarm.WARNING_LEAD_S.get(first, max(alarm.WARNING_LEAD_S.values())) + UNSEEN_TEST_S


def _never() -> bool:
    """(her idle hunter's `stop_asked`: Supervisor._adopt) no hunt's stop is asked of it."""
    return False


def _not_stopping() -> None:
    """(her idle hunter's `stopping`: Supervisor._adopt) no hunt's stop has nothing more sent for it: a session's held
    or hard stop it ended on is that session's (the review of S1T-ld)."""
    return None


def _stop_there() -> bool:
    """(the agent's gate: Supervisor.front_refused) Whether lab/STOP is there (STOP_THERE); one that can't be looked at
    counts as there (fail closed: nothing brought forward): looked at with stat, not Path.exists, which says False for
    any error (os.path.exists: the review of a4df5fc1 found an unreadable lab/STOP let every bring-forward through), so
    only its absence counts as not there (no such file, no such folder on its path, or a file where one is)."""
    try:
        paths.STOP.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except (OSError, ValueError):
        return True
    return True
