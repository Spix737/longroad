//! What Apex thinks of each move, for hints and reviews.

use super::*;

impl Apex {
    /// The moves worth a thought and the chance of winning after each, best first. A move of the
    /// main phase is judged with the best plan that starts with it. `also` is always among them,
    /// except offers, which are not judged.
    pub fn rank(&self, obs: &Observation, also: Option<Action>) -> Vec<(Action, f32)> {
        let (s, me, unseen) = (&obs.state, obs.me, &obs.unseen_dev);
        let mut legal = Vec::with_capacity(64);
        s.legal(&mut legal);
        let mut out = match s.phase {
            Phase::Main => self.rank_plans(obs, also),
            Phase::SetupSettlement => self.site_values(obs, &legal, also),
            Phase::SetupRoad => legal.iter().map(|&a| (a, self.setup_value_after(s, a, obs))).collect(),
            Phase::TradeRespond => {
                let (now, gain) = self.gain_of_offer(obs);
                legal.iter().map(|&a| (a, if a == Action::Respond(true) { now + gain } else { now })).collect()
            }
            Phase::TradeChoose => legal.iter().map(|&a| (a, self.partner_value(obs, a))).collect(),
            _ => legal.iter().map(|&a| (a, self.after(s, a, me, unseen, false).1)).collect(),
        };
        out.sort_by(|a, b| descending(a.1, b.1));
        out
    }

    fn rank_plans(&self, obs: &Observation, also: Option<Action>) -> Vec<(Action, f32)> {
        /// First moves that are looked at beyond the turn.
        const FIRSTS: usize = 6;
        let (s, me, unseen) = (&obs.state, obs.me, &obs.unseen_dev);
        let mut firsts: Vec<Plan> = Vec::new();
        for plan in self.plans(s, me, unseen) {
            let a = plan.moves[0];
            if firsts.iter().all(|x| x.moves[0] != a) && (firsts.len() < FIRSTS || also == Some(a)) {
                firsts.push(plan);
            }
        }
        if let Some(a) = also.filter(|&a| !matches!(a, Action::Propose(_)) && firsts.iter().all(|x| x.moves[0] != a)) {
            let (state, value) = self.after(s, a, me, unseen, true);
            firsts.push(Plan { state, moves: vec![a], value, last: true });
        }
        firsts.iter().map(|x| (x.moves[0], self.value_after_reply(x, me, unseen))).collect()
    }
}
