"""Job-site chatbot coverage: the job-seeker questions grouped from LinkedIn's
"Search and Apply for Jobs" help topics (apply, application status, saved jobs,
alerts, job match, interview prep, company insights, career advice, preferences,
posting details), plus the requests they must not take over."""

from __future__ import annotations

import pytest

from intent_router.core.schemas import Status

NEW_INTENTS = ["jobs.apply", "jobs.application_status", "jobs.save_job", "jobs.manage_alerts", "jobs.job_match",
               "jobs.interview_prep", "jobs.company_insights", "jobs.career_advice", "jobs.update_preferences",
               "jobs.job_details"]


def test_new_intents_are_registered(service):
    ids = {i.id for i in service.registry.intents}
    assert set(NEW_INTENTS) <= ids


@pytest.mark.parametrize("text, intent", [
    ("Easy apply to the frontend developer job at Swiggy", "jobs.apply"),
    ("Did I get rejected from the Infosys job?", "jobs.application_status"),
    ("Bookmark this job so I can come back to it", "jobs.save_job"),
    ("Set up a weekly alert for data analyst openings in Pune", "jobs.manage_alerts"),
    ("Which skills do I lack for a machine learning engineer job?", "jobs.job_match"),
    ("What kind of questions does Amazon ask in a data engineer interview?", "jobs.interview_prep"),
    ("Is Cognizant a good company to work for?", "jobs.company_insights"),
    ("How can I move from a non-tech background into software development?", "jobs.career_advice"),
    ("Set my preferred job location to Hyderabad", "jobs.update_preferences"),
    ("How many applicants does this job have?", "jobs.job_details"),
])
def test_job_site_questions_route(route, text, intent):
    r = route(text)
    assert r.status is Status.success and r.intent == intent


def test_company_names_are_extracted(route):
    r = route("Has the hiring manager seen my application for the Paytm role?")
    assert r.intent == "jobs.application_status" and r.entities["company"] == "Paytm"


def test_company_is_not_a_location(route):
    r = route("What do employees say about working at Flipkart?")
    assert r.entities.get("company") == "Flipkart" and "location" not in r.entities


def test_applying_needs_confirmation(route):
    r = route("I'd like to apply for the TCS internship using my latest CV")
    assert r.intent == "jobs.apply" and r.side_effects == "write" and r.requires_confirmation


def test_alerts_keep_search_filters(route):
    r = route("Email me whenever remote React jobs show up")
    assert r.intent == "jobs.manage_alerts"
    assert r.entities["skills"] == ["React"] and r.filters["work_mode"] == "remote"


@pytest.mark.parametrize("text", ["Post a job for a Python developer on LinkedIn",
                                  "Find candidates with Python experience in Noida"])
def test_employer_side_requests_are_not_served(route, text):
    r = route(text)
    assert r.status is Status.unknown and r.intent == "unknown"


@pytest.mark.parametrize("text, intent", [
    ("Find Python jobs in Noida", "jobs.search"),
    ("Who is hiring React engineers in Chennai", "jobs.search"),
    ("What's the average salary for a Python developer in Pune?", "jobs.salary_insights"),
    ("Write a cover letter for the Amazon data analyst job", "document.create"),
    ("Remind me about my interview at 3pm tomorrow", "planning.schedule_event"),
])
def test_existing_routes_are_kept(route, text, intent):
    assert route(text).intent == intent


def test_reasoning_levels_for_job_intents(service):
    levels = {i.id: i.reasoning for i in service.registry.intents}
    assert levels["jobs.apply"] == "low" and levels["jobs.interview_prep"] == "medium"
    assert levels["jobs.career_advice"] == "medium"


def test_typo_corrector_leaves_inflected_words_alone(service):
    corrected, changes = service.engine.corrector.correct("My component re-renders forever")
    assert changes == [] and "renders" in corrected
